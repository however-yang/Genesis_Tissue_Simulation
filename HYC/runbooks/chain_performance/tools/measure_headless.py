"""Measure the existing HYC coupled chain without windows or solver changes.

Writes raw samples after sampling, does not change physics parameters, and refuses
to overwrite a result directory. Native event/section profiling is opt-in.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np

from HYC.HYCtissue import coupling
from HYC.HYCtissue.run import frame_record
from HYC.senario_control.parameters import HYC_CONFIG_PATH


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def statistics(values):
    data = np.asarray(values, dtype=float)
    return {
        "count": len(values),
        "mean_ms": float(data.mean()),
        "p50_ms": float(np.percentile(data, 50)),
        "p95_ms": float(np.percentile(data, 95)),
        "p99_ms": float(np.percentile(data, 99)),
        "max_ms": float(data.max()),
    }


def write_result(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("kidney", "wall", "wall-traction", "flap"), default="kidney")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--profile", choices=("off", "events", "sections"), default="off")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dll", type=Path, default=coupling.DEFAULT_DLL)
    args = parser.parse_args()
    if args.frames <= 0 or args.warmup < 0:
        parser.error("frames must be positive and warmup nonnegative")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "status": "running", "scene": args.scene, "case": "hold_no_cut",
        "frames": args.frames, "warmup": args.warmup, "profile": args.profile,
        "python": sys.version, "platform": platform.platform(),
        "dll_path": str(args.dll.resolve()), "dll_sha256": digest(args.dll),
        "config_path": str(HYC_CONFIG_PATH.resolve()), "config_sha256": digest(HYC_CONFIG_PATH),
        "instrumentation": "Python wrappers plus optional native profiling; no solver changes",
        "limitations": ["short initial hold; no acquired-grasp/twist/cut performance coverage", "no rendering or UI timing", "surface read and JSON encoding are sampled separately each frame"],
    }
    write_result(output / "metadata.json", metadata)
    samples = []
    current = defaultdict(float)
    current_calls = defaultdict(int)
    current_native = defaultdict(float)
    native_profile = []
    sections_text = None

    def timed(name, original):
        def wrapped(*call_args, **kwargs):
            start = perf_counter_ns()
            try:
                return original(*call_args, **kwargs)
            finally:
                current[name] += (perf_counter_ns() - start) / 1e6
        return wrapped

    init_start = perf_counter_ns()
    try:
        with coupling.CoupledSession(args.scene, dll_path=args.dll) as session:
            metadata["initialization_ms"] = (perf_counter_ns() - init_start) / 1e6
            metadata.update({
                "dt_s": session.settings.dt, "substeps": session.settings.substeps,
                "contact_model": session.settings.contact_model,
                "contact_refine_passes": session.settings.contact_refine_passes,
                "nodes": len(session.native.grid.positions),
                "initial_native_substeps": session.frame.native_substeps,
                "initial_surface_triangles": len(session.frame.surface.triangles),
                "grasper_guided": session.settings.grasper_guided,
                "scissors_guided": session.settings.scissors_guided,
            })
            print(f"Initialized {args.scene}: nodes={metadata['nodes']}, substeps={metadata['substeps']}", flush=True)
            session.submit({"is_cutting": False})
            for _ in range(args.warmup):
                session.step(include_surface=False)

            dll = session.native.dll
            profile_enable = profile_read = None
            if args.profile == "events":
                profile_enable, profile_read = dll.LCS_ProfileEnable, dll.LCS_ProfileRead
                profile_enable.argtypes, profile_enable.restype = [ct.c_int], None
                profile_read.argtypes, profile_read.restype = [ct.c_int, ct.POINTER(ct.c_float)], ct.c_int
                profile_enable(1)
            elif args.profile == "sections":
                profile_enable, profile_read = dll.LCS_ProfileSections, dll.LCS_ProfileSectionsRead
                profile_enable.argtypes, profile_enable.restype = [ct.c_int], None
                profile_read.argtypes, profile_read.restype = [ct.c_void_p, ct.c_int], ct.c_int
                profile_enable(1)
                metadata["limitations"].append("section profiling bypasses some captured graph execution; diagnostic totals are not production timing")

            original_check = session.native.check

            def checked(name, *call_args):
                start = perf_counter_ns()
                try:
                    return original_check(name, *call_args)
                finally:
                    current_native[name] += (perf_counter_ns() - start) / 1e6
                    current_calls[name] += 1

            with (
                patch.object(session.driver, "apply_inputs", timed("input_apply_ms", session.driver.apply_inputs)),
                patch.object(coupling, "instrument_commands", timed("command_pack_ms", coupling.instrument_commands)),
                patch.object(session.native, "check", checked),
                patch.object(session.native, "observe", timed("observation_ms", session.native.observe)),
                patch.object(session.native, "controls", timed("hyc_feedback_ms", session.native.controls)),
                patch.object(session, "_sync", timed("python_sync_ms", session._sync)),
            ):
                for _ in range(args.frames):
                    current.clear()
                    current_calls.clear()
                    current_native.clear()
                    before = session.frame.native_substeps
                    start = perf_counter_ns()
                    frame = session.step(include_surface=False)
                    step_ms = (perf_counter_ns() - start) / 1e6
                    if frame.native_substeps - before != session.settings.substeps:
                        raise RuntimeError("Unexpected native substep count")
                    if frame.observation.scissors.loads.fractures:
                        raise RuntimeError("No-cut holding probe observed cutting fracture")
                    # Snapshot step-side calls before optional read-only work below.
                    sample = dict(current)
                    sample.update({
                        "step": frame.step, "step_no_surface_ms": step_ms,
                        "native_submit_ms": current_native["LCS_HYC_Submit"],
                        "gravity_ms": current_native["LCS_SetGravity"],
                        "native_step_ms": current_native["LCS_Step"],
                        "finalize_ms": current_native["LCS_Finalize"],
                        "refine_ms": current_native["LCS_RefineContactSurface"],
                        "native_calls_ms": dict(current_native),
                        "native_calls_count": dict(current_calls),
                        "grip_points": frame.observation.grip_points,
                        "native_substeps": frame.native_substeps,
                    })
                    accounted = sum(sample.get(k, 0.0) for k in (
                        "input_apply_ms", "command_pack_ms", "native_submit_ms", "gravity_ms",
                        "native_step_ms", "finalize_ms", "refine_ms", "observation_ms",
                        "hyc_feedback_ms", "python_sync_ms",
                    ))
                    sample["python_residual_ms"] = step_ms - accounted
                    start = perf_counter_ns()
                    surface = session.surface()
                    sample["surface_read_ms"] = (perf_counter_ns() - start) / 1e6
                    sample["surface_triangles"] = len(surface.triangles)
                    sample["surface_array_bytes"] = sum(a.nbytes for a in (surface.vertices, surface.normals, surface.triangles, surface.anchors))
                    start = perf_counter_ns()
                    encoded = json.dumps(frame_record(frame), allow_nan=False)
                    sample["feedback_json_encode_ms"] = (perf_counter_ns() - start) / 1e6
                    sample["feedback_json_chars"] = len(encoded)
                    if args.profile == "events":
                        times = (ct.c_float * 3)()
                        if profile_read(session.settings.substeps, times) != 0:
                            raise RuntimeError("Native event profile read failed")
                        native_profile.append(list(times))
                    samples.append(sample)
            if args.profile == "sections":
                capacity = profile_read(None, 0)
                if capacity <= 0:
                    raise RuntimeError("Native section profile returned no buffer size")
                buffer = ct.create_string_buffer(capacity)
                if profile_read(buffer, capacity) != 0:
                    raise RuntimeError("Native section profile read failed")
                sections_text = buffer.value.decode("utf-8")
            if profile_enable is not None:
                profile_enable(0)
            metadata["final_native_substeps"] = session.frame.native_substeps
            metadata["final_user_step"] = session.frame.step
        metadata["status"] = "completed"
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = repr(error)
        raise
    finally:
        write_result(output / "metadata.json", metadata)
        write_result(output / "samples.json", samples)
        if native_profile:
            write_result(output / "native_events_ms.json", native_profile)
        if sections_text is not None:
            (output / "native_sections.txt").write_text(sections_text, encoding="utf-8")
        if samples:
            fields = [key for key in samples[0] if key.endswith("_ms") and isinstance(samples[0][key], (float, int))]
            summary = {key: statistics([sample[key] for sample in samples]) for key in fields}
            write_result(output / "summary.json", summary)
            print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
