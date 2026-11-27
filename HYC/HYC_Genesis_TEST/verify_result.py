"""Validate recorded native feedback and an in-memory Genesis rendering check."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from HYC.senario_control.external_io import read_json, write_json
from HYC.senario_control.parameters import HYC_CONFIG_PATH
from HYC.senario_control.parameters.scene import load_config, resolve_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HYC_CONFIG_PATH)
    parser.add_argument("--scene", default="wall")
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    config = replace(load_config(args.config), scene=args.scene)
    settings = resolve_settings(config)
    summary = read_json(args.output / "summary.json")
    frames = [json.loads(line) for line in (args.output / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(frames) != args.steps or summary["step"] != args.steps:
        raise ValueError(f"Expected {args.steps} complete user frames; got {len(frames)}")
    for index, frame in enumerate(frames, 1):
        if frame["step"] != index:
            raise ValueError("Recorded user frames must be consecutive")
        if frame["native_substeps"] != summary["initial_native_substeps"] + index * settings.substeps:
            raise ValueError("Native substep count must match the shared frame clock")
        np.testing.assert_allclose(frame["time_s"], index * settings.dt, atol=1e-12, rtol=0)
    if summary["surface_triangles"] is None or summary["surface_triangles"] <= 0:
        raise ValueError("The final coupled frame must include a reconstructed tissue surface")
    if [state["name"] for state in summary["controls"]] != ["grasper", "scissors"]:
        raise ValueError("Native feedback must contain the grasper and scissors in that order")
    for instrument, state in zip((config.grasper, config.scissors), summary["controls"]):
        actual = np.array(state["actual"])
        commanded = np.array(state["commanded"])
        if actual.shape != (6, 4, 4) or commanded.shape != (6, 4, 4):
            raise ValueError("Native feedback must contain six link transforms per instrument")
        if not np.isfinite(actual).all() or not np.isfinite(commanded).all():
            raise ValueError("Native link transforms must remain finite")
        rotations = actual[:, :3, :3]
        np.testing.assert_allclose(rotations.transpose(0, 2, 1) @ rotations,
                                   np.broadcast_to(np.eye(3), rotations.shape), atol=2e-6, rtol=0)
        np.testing.assert_allclose(actual[3, :3, 3], state["actual_hinge_cm"], atol=2e-6, rtol=0)
        tip = np.array((instrument.jaw_length_cm, 0, 0, 1))
        gap = np.linalg.norm((actual[4] @ tip)[:3] - (actual[5] @ tip)[:3])
        np.testing.assert_allclose(gap, state["actual_gap_cm"], atol=2e-6, rtol=0)
    render_check = read_json(args.output / "render_check.json")
    image_shape = render_check["image_shape"]
    if (render_check["passed"] is not True or len(image_shape) != 3 or image_shape[2] != 3
            or min(image_shape[:2]) <= 0 or render_check["step"] != summary["step"]
            or render_check["native_substeps"] != summary["native_substeps"]):
        raise ValueError("Genesis rendering check must match the final coupled frame")
    write_json(args.output / "checks.json", {"passed": True, "frames": len(frames),
               "native_substeps": summary["native_substeps"], "surface_triangles": summary["surface_triangles"],
               "image_shape": image_shape})
    print(f"PASS: {len(frames)} frames, native clock, actual link poses, jaw gaps, tissue surface and Genesis image")


if __name__ == "__main__":
    main()
