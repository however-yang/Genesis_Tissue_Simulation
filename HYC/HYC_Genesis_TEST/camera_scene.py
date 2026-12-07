"""Inspect the visible scene camera at the teacher's default position."""
import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from HYC.senario_control.external_io import write_json
from HYC.HYCtissue.coupling import CoupledSession

from HYC.HYC_Genesis_TEST.rotate_then_cut import ScenarioDisplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-pos", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--camera-lookat", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--camera-view", choices=("observer", "camera"), default="observer")
    parser.add_argument("--headless", action="store_true", help="Check both views without a window or image files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    now = datetime.now(timezone(timedelta(hours=8)))
    output = (Path(__file__).parent / "results" / now.strftime("camera-%Y%m%d-%H%M%S-%f")
              if args.output is None else args.output.resolve())
    output.mkdir(parents=True, exist_ok=True)
    display = None
    try:
        with CoupledSession("wall-traction") as session:
            display = ScenarioDisplay(session, output, args.headless, camera_pos=args.camera_pos,
                                       camera_lookat=args.camera_lookat, camera_view=args.camera_view)
            display.check_frame(session.frame)
            if not args.headless:
                while display.show(session.frame):
                    pass
            write_json(output / "camera_state.json", asdict(display.camera_object.state()))
    finally:
        if display is not None:
            display.close()
    print(f"Scene camera state: {output}")


if __name__ == "__main__":
    main()
