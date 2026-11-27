"""Read sample external inputs and save motion results for inspection."""
import argparse
from pathlib import Path

from HYC.senario_control.instrument_control import Grasper, Scissors, load_config
from HYC.senario_control.instrument_driver import MotionBridge
from HYC.senario_control.parameters import HYC_CONFIG_PATH
from HYC.senario_control.external_io import load_sequence, write_json
from HYC.senario_control.external_io.paths import MOTION_SAMPLE_INPUT_PATH, MOTION_OUTPUT_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MOTION_SAMPLE_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=MOTION_OUTPUT_PATH)
    args = parser.parse_args()
    sequence = load_sequence(args.input)
    # The test caller supplies configured instances; the driver never creates instruments.
    configured = load_config(HYC_CONFIG_PATH)
    bridge = MotionBridge(Grasper(configured.grasper), Scissors(configured.scissors))
    frames = []
    step_count = 0
    for stage in sequence["stages"]:
        bridge.submit(stage["input"])
        for _ in range(stage["steps"]):
            frame = bridge.step(dt_s=sequence["dt_s"])
            step_count += 1
            frame["step"] = step_count
            frame["time_s"] = step_count * sequence["dt_s"]
            frame["stage"] = stage["name"]
            frames.append(frame)
    write_json(args.output, frames)
    print(f"Computed {step_count} motion steps over {step_count * sequence['dt_s']:.3f} seconds: {args.output}")


if __name__ == "__main__":
    main()
