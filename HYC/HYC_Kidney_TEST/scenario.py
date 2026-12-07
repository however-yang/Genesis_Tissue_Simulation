"""Grasp kidney tissue, twist all three wrist coordinates and cut with one fixed camera."""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import sys

import numpy as np

from HYC.senario_control.external_io import load_sequence, write_json
from HYC.HYC_External_Driver import ExternalMotionDriver
from HYC.test_scenarios import scenario_path
from HYC.HYC_Genesis_TEST.rotate_then_cut import ScenarioResult, cut, rotate, run_tissue_stages

from HYC.HYC_Kidney_TEST.fixed_view import FixedKidneyDisplay


@dataclass
class KidneyResult(ScenarioResult):
    scene: str = "kidney"
    is_camera_fixed: bool = False
    camera_position_m: tuple[float, float, float] = ()
    camera_lookat_m: tuple[float, float, float] = ()
    final_step: int = 0
    native_substeps: int = 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without a window; no images are saved")
    parser.add_argument("--phase", choices=("grasp", "rotation", "full"), default="full")
    parser.add_argument("--rotation-input", type=Path, default=scenario_path("kidney-twist"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    now = datetime.now(timezone(timedelta(hours=8)))
    output = (Path(__file__).parent / "results" / now.strftime("kidney-%Y%m%d-%H%M%S-%f")
              if args.output is None else args.output.resolve())
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(output / "run.log", encoding="utf-8")])
    result = KidneyResult("kidney-grasp-twist-cut")
    display = None
    try:
        with ExternalMotionDriver(mode="coupled", scene="kidney") as driver:
            session = driver.session
            assert session is not None and session.scene.shape is not None
            sequence = load_sequence(args.rotation_input,
                                     instruments={"grasper": session.grasper, "scissors": session.scissors})
            if not np.isclose(sequence["dt_s"], driver.dt_s, rtol=1e-6, atol=0):
                raise ValueError("Kidney twist input dt_s must match the tissue timestep")
            display = FixedKidneyDisplay(session, output, args.headless)
            result.camera_position_m, result.camera_lookat_m = session.scene.shot
            split = next(index for index, stage in enumerate(session.scene.stages) if stage.name == "blade_approach")
            finish = next(index for index, stage in enumerate(session.scene.stages) if stage.name == "extract")
            grasp_stages = session.scene.stages[:split]
            cut_stages = session.scene.stages[split:finish]
            completed = run_tissue_stages(session, display, result, grasp_stages, phase="grasping")
            if completed and session.frame.observation.grip_points <= 0:
                raise RuntimeError("The grasper did not acquire actual kidney tissue")
            if completed and args.phase in ("rotation", "full"):
                completed = rotate(session, display, result, args.rotation_input, grasped=True)
            if completed and args.phase == "full":
                completed = cut(session, display, result, stages=cut_stages,
                                initial_command=grasp_stages[-1].command, hold_grasper=True)
                np.testing.assert_allclose(session.frame.controls[0].targets_deg[:3],
                                           result.rotations[-1].target_deg, rtol=0, atol=2e-5)
            display.check_camera()
            result.is_camera_fixed = True
            result.final_step = session.frame.step
            result.native_substeps = session.frame.native_substeps
            if result.final_step != result.grasping_frames + result.rotation_frames + result.cutting_frames:
                raise RuntimeError("The kidney scenario must use one continuous session without resets")
            if result.native_substeps != session.initial_substeps + result.final_step * session.settings.substeps:
                raise RuntimeError("Kidney native substeps must match the shared clock")
            result.status = "passed" if completed else "stopped"
            write_json(output / "summary.json", asdict(result))
            if completed:
                display.hold()
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        result.status = "failed"
        result.error = str(error)
        logging.error("FAIL: %s", error)
    finally:
        if display is not None:
            display.close()
        write_json(output / "summary.json", asdict(result))
    logging.info("%s | summary=%s", result.status.upper(), output / "summary.json")
    return 0 if result.status == "passed" else 1
