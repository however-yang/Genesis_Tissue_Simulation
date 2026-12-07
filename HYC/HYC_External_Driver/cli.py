"""Run external dictionaries, JSON trajectories or keyboard commands using Python."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from itertools import islice
import json
from pathlib import Path
import sys

from HYC.senario_control.external_io import load_sequence, to_json_value
from HYC.senario_control.external_io.paths import resolve_input_path
from HYC.senario_control.parameters import HYC_CONFIG_PATH
from HYC.HYCtissue.run import frame_record
from HYC.test_scenarios import SCENARIOS, scenario_path

from HYC.HYC_External_Driver.driver import ExternalMotionDriver, PythonMotionFrame
from HYC.HYC_External_Driver.viewer import MotionViewer


def record_frame(frame):
    return asdict(frame) if isinstance(frame, PythonMotionFrame) else frame_record(frame)


def input_frames(driver, args):
    if args.input is not None:
        yield from driver.replay(args.input)
    elif args.stdin:
        for line in sys.stdin:
            if line.strip():
                yield driver.step(line, stage="stdin")
    else:
        assert args.steps is not None
        for _ in range(args.steps):
            yield driver.step()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("python", "coupled"), default="coupled")
    parser.add_argument("--scene", choices=("wall", "wall-traction", "kidney", "flap"), default="wall-traction")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dt", type=float, help="Fixed timestep; coupled mode must match the tissue configuration")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="External JSON trajectory")
    source.add_argument("--case", choices=tuple(SCENARIOS), help="Named JSON scenario in HYC/test_scenarios")
    source.add_argument("--stdin", action="store_true", help="Read one command mapping per line; requires --headless")
    parser.add_argument("--list-cases", action="store_true", help="List JSON scenarios without starting a session")
    parser.add_argument("--steps", type=int, help="Optional limit on the number of driven frames")
    parser.add_argument("--headless", action="store_true", help="Run without a display; no screenshots are saved")
    parser.add_argument("--autoplay", action="store_true", help="Start sequence playback automatically (default: paused)")
    parser.add_argument("--output", type=Path, help="Optional JSONL feedback file; omitted means no file output")
    args = parser.parse_args(argv)
    if args.list_cases:
        try:
            for name, path in SCENARIOS.items():
                sequence = load_sequence(path)
                frames = sum(stage["steps"] for stage in sequence["stages"])
                print(f"{name}: dt={sequence['dt_s']:g} s, frames={frames}, file={path}")
        except (OSError, ValueError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
        return 0
    if args.case is not None:
        args.input = scenario_path(args.case)
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.stdin and not args.headless:
        parser.error("--stdin requires --headless so waiting for input does not block a window")
    if args.output is not None:
        source_paths = (args.input, None if args.input is None else resolve_input_path(args.input),
                        HYC_CONFIG_PATH if args.config is None else args.config)
        if any(path is not None and args.output.resolve() == path.resolve() for path in source_paths):
            parser.error("Feedback output must not overwrite an input or configuration file")
    has_source = args.input is not None or args.stdin or args.steps is not None
    if not has_source and (args.mode == "python" or args.headless):
        parser.error("Use --input, --stdin or --steps for a run without keyboard control")
    viewer = None
    try:
        dt_s = args.dt
        if dt_s is None and args.mode == "python" and args.input is not None:
            dt_s = load_sequence(args.input)["dt_s"]
        with ExitStack() as resources:
            driver = resources.enter_context(ExternalMotionDriver(mode=args.mode, config=args.config,
                                                                  scene=args.scene, dt_s=dt_s))
            output = None
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                output = resources.enter_context(args.output.open("w", encoding="utf-8"))
            if args.mode == "coupled" and not args.headless:
                viewer = MotionViewer(driver)
                resources.callback(viewer.close)
            is_manual = viewer is not None and args.input is None and not args.stdin
            frames = viewer.manual(args.steps) if is_manual else input_frames(driver, args)
            if not is_manual and args.steps is not None:
                frames = islice(frames, args.steps)
            def report_frames(source):
                for frame in source:
                    if output is not None or args.stdin:
                        line = json.dumps(to_json_value(record_frame(frame)), allow_nan=False)
                        if output is not None:
                            output.write(line + "\n")
                            output.flush()
                        if args.stdin:
                            print(line, flush=True)
                    yield frame
            completed = True
            if viewer is not None and not is_manual:
                completed = viewer.play(report_frames(frames), autoplay=args.autoplay)
            else:
                for _ in report_frames(frames):
                    pass
            if viewer is not None and not is_manual and completed and viewer.is_open(-1):
                viewer.hold(playback_state="FINISHED")
            destination = sys.stderr if args.stdin else sys.stdout
            print(f"Completed {driver.frame.step} frames at dt={driver.dt_s:g} s; mode={driver.mode}",
                  file=destination, flush=True)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 1
    return 0
