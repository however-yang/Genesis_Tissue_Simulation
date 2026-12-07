"""Exercise input_motion and step explicitly, with a coupled demo window by default."""
import argparse
from contextlib import ExitStack
from itertools import islice
import sys

import numpy as np

from HYC.HYC_External_Driver import ExternalMotionDriver, input_motion
from HYC.HYC_External_Driver.viewer import MotionViewer
from HYC.senario_control.external_io import load_sequence, validate_sequence
from HYC.test_scenarios import SCENARIOS, scenario_path


def interface_frames(driver, sequence, *, include_surface=False):
    """Preflight the sequence, then call the public input API once per stage."""
    sequence = validate_sequence(sequence, configs=driver.input_context.configs)
    if not sequence["stages"]:
        raise ValueError("Interface demo requires at least one stage")
    if not np.isclose(sequence["dt_s"], driver.dt_s, rtol=1e-6, atol=0):
        raise ValueError("JSON dt_s must match the driver timestep")
    def advance_frames():
        for stage in sequence["stages"]:
            receipt = input_motion(driver, stage["input"])
            print(f"API input_motion: stage={stage['name']}, submission={receipt.sequence}", flush=True)
            for _ in range(stage["steps"]):
                yield driver.step(stage=stage["name"], include_surface=include_surface)
    return advance_frames()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(SCENARIOS), default="external-motion")
    parser.add_argument("--mode", choices=("python", "coupled"), default="coupled")
    parser.add_argument("--scene", choices=("wall", "wall-traction", "kidney", "flap"), default="wall-traction")
    parser.add_argument("--headless", action="store_true", help="Disable the coupled demo window")
    parser.add_argument("--autoplay", action="store_true", help="Start window playback automatically (default: paused)")
    parser.add_argument("--steps", type=int, help="Stop after this many user frames")
    args = parser.parse_args(argv)
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    try:
        sequence = load_sequence(scenario_path(args.case))
        with ExitStack() as resources:
            driver = resources.enter_context(ExternalMotionDriver(
                mode=args.mode, scene=args.scene,
                dt_s=sequence["dt_s"] if args.mode == "python" else None,
            ))
            show_window = args.mode == "coupled" and not args.headless
            frames = interface_frames(driver, sequence, include_surface=show_window)
            viewer = None
            if show_window:
                viewer = MotionViewer(driver)
                resources.callback(viewer.close)
            if args.steps is not None:
                frames = islice(frames, args.steps)
            completed = True
            if viewer is not None:
                completed = viewer.play(frames, autoplay=args.autoplay)
            else:
                for _ in frames:
                    pass
            print(f"API driver.step: completed={driver.frame.step}, mode={args.mode}, dt={driver.dt_s:g}s", flush=True)
            if viewer is not None and completed and viewer.is_open(-1):
                viewer.hold(playback_state="FINISHED")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
