"""Test grasper joint rotation, then grasp and cut tissue with actual Genesis feedback."""
import argparse
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sys

import numpy as np

import cv2

from HYC.senario_control.external_io import load_sequence, write_json
from HYC.test_scenarios import scenario_path
from HYC.HYCtissue.coupled_view import CoupledView
from HYC.HYCtissue.coupling import CoupledSession
from HYC.HYCtissue.grid import to_genesis
from HYC.HYCtissue.run import annotate_frame, frame_record

from HYC.HYC_Genesis_TEST.camera_object import SceneCameraObject


@dataclass
class RotationResult:
    stage: str
    target_deg: tuple[float, float, float]
    angles_deg: list[float]


@dataclass
class ScenarioResult:
    phase: str
    status: str = "running"
    rotation_frames: int = 0
    grasping_frames: int = 0
    grip_before_rotation: int = 0
    min_grip_during_rotation: int | None = None
    initial_grasp_core_points: int = 0
    min_original_core_retained: int | None = None
    grip_after_rotation: int = 0
    rotation_tissue_displacement_cm: float = 0.0
    max_grasper_load_n: float = 0.0
    cutting_frames: int = 0
    fractures: int = 0
    max_grip_points: int = 0
    max_left_load_n: float = 0.0
    max_right_load_n: float = 0.0
    surface_triangles: int = 0
    error: str | None = None
    rotations: list[RotationResult] = field(default_factory=list)


class ScenarioDisplay:
    def __init__(self, session, output, headless, *, camera_pos=None, camera_lookat=None, camera_view="observer"):
        self.session = session
        self.output = output
        self.headless = headless
        self.window = "HYC Genesis | rotate, grasp and cut"
        self.observer_pose = (tuple(np.array(session.scene.shot[1]) + (.16, -.20, .14)), session.scene.shot[1])
        self.view = CoupledView(session.settings, session.config, scene=session.scene,
                                observer_camera=self.observer_pose)
        self.camera_object = SceneCameraObject(self.view, session.scene.shot)
        self.camera_object.mode = camera_view
        if camera_pos is not None or camera_lookat is not None:
            self.camera_object.set_pose(session.scene.shot[0] if camera_pos is None else camera_pos,
                                        session.scene.shot[1] if camera_lookat is None else camera_lookat)
        if not headless:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window, 960, 720)

    def rotation_camera(self, clearance_cm):
        state = self.session.frame.controls[0]
        config = self.session.config.grasper
        span = np.linalg.norm(np.array(config.pitch.origin_cm) + np.array(config.yaw.origin_cm))
        points = list(state.actual[:, :3, 3])
        points.append(state.actual[0, :3, 3] - state.actual[0, :3, 0] * (config.shaft_length_cm - span))
        tip = np.array((config.jaw_length_cm, 0, 0, 1))
        points.extend((transform @ tip)[:3] for transform in state.actual[4:6])
        points = np.stack(points)
        points = to_genesis(np.concatenate((points, points + clearance_cm)))
        points = np.concatenate((points, self.camera_object.bounds()))
        low, high = points.min(axis=0), points.max(axis=0)
        target = (low + high) / 2
        direction = np.array((1, -1, .65))
        direction /= np.linalg.norm(direction)
        distance = max(np.max(high - low) * 2.5, .12)
        self.camera_object.observer.set_pose(pos=target + distance * direction, lookat=target, up=(0, 0, 1))

    def cutting_camera(self):
        self.camera_object.observer.set_pose(pos=self.observer_pose[0], lookat=self.observer_pose[1], up=(0, 0, 1))

    def show(self, frame):
        if self.headless:
            return True
        image = self.render(frame)
        cv2.imshow(self.window, image)
        key = cv2.waitKey(max(1, round(self.session.settings.dt * 1000))) & 255
        if key == 32:
            logging.info("Paused. SPACE continues; ESC exits.")
            while True:
                key = cv2.waitKey(30) & 255
                if key in (32, 27) or cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                self.handle_camera_key(key)
                cv2.imshow(self.window, self.render(frame))
        self.handle_camera_key(key)
        return key != 27 and cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) >= 1

    def handle_camera_key(self, key):
        if key == ord("f"):
            self.rotation_camera(np.zeros(3))
        else:
            try:
                self.camera_object.handle_key(key)
            except ValueError as error:
                logging.warning("Camera move rejected: %s", error)

    def render(self, frame):
        self.view.update_frame(frame)
        image = (self.camera_object.render_observer() if self.camera_object.mode == "observer"
                 else self.camera_object.render_camera())
        annotate_frame(image, frame, "grasper", demo=True)
        observation = frame.observation
        feedback = (f"grip points={observation.grip_points} | jaw load={sum(observation.jaw_load_n):.3f} N "
                    f"| fractures={observation.scissors.loads.fractures}")
        cv2.putText(image, feedback, (12, 140), cv2.FONT_HERSHEY_SIMPLEX, .46, (235, 235, 235), 1, cv2.LINE_AA)
        position = "/".join(f"{value:.3f}" for value in self.camera_object.camera.pos)
        controls = (f"View={self.camera_object.mode} | V switch | WASD/[] camera | R reset | F fit "
                    f"| camera XYZ(m)={position}")
        cv2.putText(image, controls, (12, 164), cv2.FONT_HERSHEY_SIMPLEX, .42, (235, 235, 235), 1, cv2.LINE_AA)
        return image

    def check_frame(self, frame):
        """Check both views in memory without saving screenshots."""
        if frame.surface is None:
            frame = replace(frame, surface=self.session.surface())
        if not np.isfinite(frame.surface.vertices).all() or len(frame.surface.triangles) == 0:
            raise RuntimeError("The displayed tissue surface must be finite and nonempty")
        image = self.render(frame)
        other = (self.camera_object.render_camera() if self.camera_object.mode == "observer"
                 else self.camera_object.render_observer())
        if any(view.ndim != 3 or np.ptp(view) == 0 for view in (image, other)):
            raise RuntimeError("Both camera views must show visible scene variation")
        write_json(self.output / "camera_state.json", asdict(self.camera_object.state()))

    def hold(self):
        if not self.headless:
            logging.info("Sequence complete. ESC or closing the window exits.")
            while cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) >= 1:
                key = cv2.waitKey(30) & 255
                if key == 27:
                    break
                self.handle_camera_key(key)
                cv2.imshow(self.window, self.render(self.session.frame))

    def close(self):
        if not self.headless:
            cv2.destroyWindow(self.window)
        self.view.close()


def rotate(session, display, result, path, *, grasped=False):
    sequence = load_sequence(path, instruments={"grasper": session.grasper, "scissors": session.scissors})
    if not np.isclose(sequence["dt_s"], session.settings.dt, atol=0, rtol=1e-6):
        raise ValueError("Rotation input dt_s must match the tissue session dt")
    clearance = np.zeros(3) if grasped else np.array((0, 2, 0))
    display.rotation_camera(clearance)
    display.check_frame(session.frame)
    baseline = None
    grasp_core = None
    if grasped:
        result.grip_before_rotation = session.frame.observation.grip_points
        if result.grip_before_rotation <= 0:
            raise RuntimeError("Acquire actual tissue before rotating the grasper")
        baseline = session.frame.observation.nodes.copy()
        grasp_core = session.frame.observation.grip_flags > 0
        result.initial_grasp_core_points = np.count_nonzero(grasp_core)
        if result.initial_grasp_core_points == 0:
            raise RuntimeError("The acquired grasp must contain active tissue core bindings")
    else:
        session.submit({"grasper": {"base_position_cm": (session.grasper.base[:3, 3] + clearance).tolist()},
                        "is_cutting": False})
        logging.info("ROTATION: parking the grasper above tissue")
    with (display.output / "rotation.jsonl").open("w", encoding="utf-8") as log:
        if not grasped:
            for _ in range(90):
                frame = session.step(stage="rotation_clearance", include_surface=not display.headless)
                result.rotation_frames += 1
                log.write(json.dumps(frame_record(frame)) + "\n")
                if not display.show(frame):
                    return False
        for stage in sequence["stages"]:
            logging.info("ROTATION: %s", stage["name"])
            session.submit(stage["input"])
            for _ in range(stage["steps"]):
                frame = session.step(stage=stage["name"], include_surface=not display.headless)
                result.rotation_frames += 1
                if frame.observation.scissors.loads.fractures:
                    raise RuntimeError("Rotation phase must keep cutting permission disabled")
                if grasped:
                    grip = frame.observation.grip_points
                    if grip <= 0:
                        raise RuntimeError(f"Lost the acquired grasp during {stage['name']} at step {frame.step}")
                    result.min_grip_during_rotation = (grip if result.min_grip_during_rotation is None
                                                      else min(result.min_grip_during_rotation, grip))
                    retained = np.count_nonzero(grasp_core & (frame.observation.grip_flags > 0))
                    result.min_original_core_retained = (retained if result.min_original_core_retained is None
                                                         else min(result.min_original_core_retained, retained))
                    if retained == 0:
                        raise RuntimeError("All original tissue core bindings were lost during rotation")
                    displacement = np.max(np.linalg.norm(frame.observation.nodes - baseline, axis=1))
                    result.rotation_tissue_displacement_cm = max(result.rotation_tissue_displacement_cm, displacement)
                    result.max_grasper_load_n = max(result.max_grasper_load_n, sum(frame.observation.jaw_load_n))
                    if not np.isfinite(frame.observation.nodes).all():
                        raise RuntimeError("Grasped tissue must remain finite throughout joint rotation")
                log.write(json.dumps(frame_record(frame)) + "\n")
                if not display.show(frame):
                    return False
            target = tuple(stage["input"]["grasper"][field] for field in ("roll_deg", "pitch_deg", "yaw_deg"))
            np.testing.assert_allclose(frame.controls[0].angles_deg[:3], target, atol=2e-5, rtol=0)
            display.check_frame(frame)
            result.rotations.append(RotationResult(stage["name"], target,
                                                   frame.controls[0].angles_deg.tolist()))
    if grasped:
        result.grip_after_rotation = session.frame.observation.grip_points
        logging.info("PASS: maintained actual grasp while rotating all three grasper joints")
    else:
        np.testing.assert_allclose(session.frame.controls[0].angles_deg[:3], 0, atol=2e-5, rtol=0)
        logging.info("PASS: all three grasper joints reached their targets and returned home")
    return True


def run_tissue_stages(session, display, result, stages, *, phase, initial_command=None, hold_grasper=False):
    boundaries = session.step_count + np.cumsum([stage.steps for stage in stages])
    stage_index = 0
    previous = None
    with (display.output / f"{phase}.jsonl").open("w", encoding="utf-8") as log:
        for frame in session.run_stages(stages, include_surface=not display.headless,
                                       initial_command=initial_command, hold_grasper=hold_grasper):
            if frame.stage != previous:
                logging.info("%s: [%04d] %s", phase.upper(), frame.step, frame.stage)
                previous = frame.stage
            if phase == "grasping":
                result.grasping_frames += 1
            else:
                result.cutting_frames += 1
            loads = frame.observation.scissors.loads
            result.fractures = max(result.fractures, loads.fractures)
            result.max_grip_points = max(result.max_grip_points, frame.observation.grip_points)
            result.max_left_load_n = max(result.max_left_load_n, loads.left_n)
            result.max_right_load_n = max(result.max_right_load_n, loads.right_n)
            if not np.isfinite(frame.observation.nodes).all():
                raise RuntimeError("Tissue nodes must remain finite")
            if hold_grasper and frame.observation.grip_points <= 0:
                raise RuntimeError(f"Lost the held tissue during cutting at step {frame.step}")
            if frame.native_substeps != session.initial_substeps + frame.step * session.settings.substeps:
                raise RuntimeError("Native substeps must match the shared physical clock")
            log.write(json.dumps(frame_record(frame)) + "\n")
            if not display.show(frame):
                return False
            if frame.step == boundaries[stage_index]:
                display.check_frame(frame)
                stage_index += 1
    return True


def cut(session, display, result, *, stages=None, initial_command=None, hold_grasper=False):
    display.cutting_camera()
    stages = session.scene.stages if stages is None else stages
    if not run_tissue_stages(session, display, result, stages, phase="cutting",
                             initial_command=initial_command, hold_grasper=hold_grasper):
        return False
    if result.max_grip_points <= 0 or result.fractures <= 0:
        raise RuntimeError("The sequence must grasp actual tissue and produce real fracture")
    if result.max_left_load_n <= .02 or result.max_right_load_n <= .02:
        raise RuntimeError("Both blades must receive actual tissue load")
    result.surface_triangles = len(session.surface().triangles)
    display.check_frame(session.frame)
    logging.info("PASS: grasped tissue and produced %d fractures", result.fractures)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("both", "rotation", "cutting"), default="both")
    parser.add_argument("--headless", action="store_true", help="Run without opening a window or saving images")
    parser.add_argument("--grasp-first", action="store_true", help="Acquire tissue, rotate while holding, then cut")
    parser.add_argument("--rotation-input", type=Path, help="External JSON for the joint rotation stages")
    parser.add_argument("--camera-pos", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Scene camera position in metres")
    parser.add_argument("--camera-lookat", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Scene camera look-at in metres")
    parser.add_argument("--camera-view", choices=("observer", "camera"), default="observer")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.grasp_first and args.phase == "cutting":
        parser.error("--grasp-first requires the rotation phase; use --phase both or rotation")
    now = datetime.now(timezone(timedelta(hours=8)))
    output = (Path(__file__).parent / "results" / now.strftime("rotation-cut-%Y%m%d-%H%M%S-%f")
              if args.output is None else args.output.resolve())
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(output / "run.log", encoding="utf-8")])
    result = ScenarioResult("grasp-rotate-cut" if args.grasp_first else args.phase)
    display = None
    try:
        with CoupledSession("wall-traction") as session:
            display = ScenarioDisplay(session, output, args.headless, camera_pos=args.camera_pos,
                                       camera_lookat=args.camera_lookat, camera_view=args.camera_view)
            completed = True
            cut_stages = None
            initial_command = None
            if args.grasp_first:
                split = next(index for index, stage in enumerate(session.scene.stages)
                             if stage.name == "blade_approach")
                grasp_stages = session.scene.stages[:split]
                cut_stages = session.scene.stages[split:]
                initial_command = grasp_stages[-1].command
                completed = run_tissue_stages(session, display, result, grasp_stages, phase="grasping")
            if args.phase in ("both", "rotation"):
                case = "grasped-rotation" if args.grasp_first else "rotation"
                rotation_input = (scenario_path(case) if args.rotation_input is None
                                  else args.rotation_input.resolve())
                if completed:
                    completed = rotate(session, display, result, rotation_input, grasped=args.grasp_first)
            if completed and args.phase in ("both", "cutting"):
                if args.phase == "both" and not args.grasp_first:
                    logging.info("Preparing initial tissue state for grasp and cutting")
                    session.reset()
                completed = cut(session, display, result, stages=cut_stages, initial_command=initial_command,
                                hold_grasper=args.grasp_first)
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


if __name__ == "__main__":
    sys.exit(main())
