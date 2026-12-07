"""Run the short HYC/Genesis chain and check rendering without saving screenshots."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from HYC.senario_control.external_io import write_json
from HYC.HYCtissue.coupled_view import CoupledView
from HYC.HYCtissue.coupling import CoupledSession
from HYC.HYCtissue.run import draw_frame, frame_record, input_sequence


@dataclass(frozen=True)
class RenderCheck:
    passed: bool
    image_shape: tuple[int, int, int]
    step: int
    native_substeps: int


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("wall", "wall-traction", "kidney", "flap"), default="wall")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    view = None
    try:
        with CoupledSession(args.scene, config=args.config) as session:
            frame = session.frame
            previous_stage = None
            with (args.output / "trajectory.jsonl").open("w", encoding="utf-8") as log:
                for frame in input_sequence(session, args.input, args.steps):
                    if frame.stage != previous_stage:
                        print(f"[{frame.step:04d}] {frame.stage}; t={frame.time_s:.3f}s", flush=True)
                        previous_stage = frame.stage
                    log.write(json.dumps(frame_record(frame)) + "\n")
            view = CoupledView(session.settings, session.config, scene=session.scene)
            image = draw_frame(view, frame, "grasper", demo=True)
            if image.ndim != 3 or image.shape[2] != 3 or np.ptp(image) == 0:
                raise ValueError("Genesis must render visible scene variation")
            check = RenderCheck(True, image.shape, frame.step, frame.native_substeps)
            write_json(args.output / "render_check.json", asdict(check))
            summary = frame_record(frame)
            summary["initial_native_substeps"] = session.initial_substeps
            write_json(args.output / "summary.json", summary)
            print(f"Completed {frame.step} HYC/tissue frames, native substeps={frame.native_substeps}")
    finally:
        if view is not None:
            view.close()


if __name__ == "__main__":
    main()
