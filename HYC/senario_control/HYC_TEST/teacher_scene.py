"""Display Python instrument motion with the original Genesis renderer.

The caller supplies fixed timesteps to MotionBridge and places each rendered part from its joint transform.
Organ backdrop nodes are removed. The remaining platform is a visual reference; tissue physics is skipped.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import cv2

from genesis.ext import pyrender

from HYC.teacher_dependencies.endoscopic_tissue.grid import to_genesis
from HYC.teacher_dependencies.endoscopic_tissue.native_backend import Settings
from HYC.teacher_dependencies.endoscopic_tissue.rendering import EndoscopicView
from HYC.senario_control.instrument_control import Grasper, Scissors, load_config
from HYC.senario_control.parameters import HYC_CONFIG_PATH
from HYC.senario_control.external_io import load_sequence
from HYC.senario_control.external_io.paths import MOTION_SAMPLE_INPUT_PATH
from HYC.senario_control.instrument_driver import MotionBridge
from HYC.senario_control.external_io.motion_input import ANGLE_FIELDS, finite_number


@dataclass
class InstrumentNodes:
    instrument: Grasper | Scissors
    shaft: pyrender.Node
    wrist: tuple[pyrender.Node, pyrender.Node, pyrender.Node]
    jaws: tuple[pyrender.Node, pyrender.Node]


class TeacherMotionView:
    """Adapt independently articulated Python poses to the teacher's existing render nodes."""

    def __init__(self, bridge, *, width=960, height=720):
        self.bridge = bridge
        poses = (bridge.grasper.pose(), bridge.scissors.pose())
        points = []
        for instrument, pose in zip((bridge.grasper, bridge.scissors), poses):
            points.extend((pose.shaft_start_cm, pose.shaft_end_cm, pose.yaw[:3, 3]))
            tip = np.array((instrument.config.jaw_length_cm, 0, 0))
            for transform in (pose.upper_jaw, pose.lower_jaw):
                points.append(transform[:3, 3] + transform[:3, :3] @ tip)
        points = to_genesis(np.stack(points))
        low, high = points.min(axis=0), points.max(axis=0)
        target = (low + high) / 2
        distance = max(np.max(high - low) * 2, .12)
        direction = np.array((1, -1, .65))
        direction /= np.linalg.norm(direction)
        camera = target + distance * direction
        self.view = EndoscopicView(Settings(jaw_length=bridge.grasper.config.jaw_length_cm, cutting_tool="scissors"),
                                   width=width, height=height, supersample=1, camera=(tuple(camera), tuple(target)))
        self.nodes = (
            InstrumentNodes(bridge.grasper, self.view.grasper_body[0], tuple(self.view.grasper_body[1:]),
                            tuple(self.view.grasper_jaws)),
            InstrumentNodes(bridge.scissors, self.view.scissors_body[3], tuple(self.view.scissors_body[:3]),
                            tuple(self.view.scissors_blades)),
        )
        keep = {id(node) for binding in self.nodes for node in (binding.shaft, *binding.wrist, *binding.jaws)}
        context = self.view.scene.visualizer.context
        with self.view.scene.visualizer.viewer_lock:
            for node in tuple(context.external_nodes.values()):
                if id(node) not in keep:
                    context.clear_debug_object(node.mesh)
        # A fill lamp makes metal joints visible against the empty test background
        lamp_pose = np.eye(4)
        lamp_pose[:3, 3] = target + distance * np.array((-.5, -.3, .6))
        context.add_node(pyrender.PointLight(color=(1, 1, 1), intensity=12 * distance**2), pose=lamp_pose)
        self.update()

    def update(self):
        for binding in self.nodes:
            pose = binding.instrument.pose()
            pitch_origin = np.array(binding.instrument.config.pitch.origin_cm)
            yaw_origin = np.array(binding.instrument.config.yaw.origin_cm)
            # Original wrist vertices share the zero-angle hinge frame; restore each part's local pivot
            for node, transform, offset in zip(binding.wrist, (pose.roll, pose.pitch, pose.yaw),
                                               (pitch_origin + yaw_origin, yaw_origin, np.zeros(3))):
                origin = transform[:3, 3] + transform[:3, :3] @ offset
                self.view.place((node,), origin, transform[:3, :3].T)
            origin = pose.shaft[:3, 3] + pose.shaft[:3, :3] @ (pitch_origin + yaw_origin)
            self.view.place((binding.shaft,), origin, pose.shaft[:3, :3].T)
            for node, transform in zip(binding.jaws, (pose.upper_jaw, pose.lower_jaw)):
                self.view.place((node,), transform[:3, 3], transform[:3, :3].T)

    def render(self, stage, step, time_s):
        self.update()
        frame, _ = self.view.render()
        lines = ["SPACE run/pause | N step | R replay | Q/Esc quit", f"{stage} | step {step} | t={time_s:.3f}s"]
        for binding in self.nodes:
            angles = ", ".join(f"{name}={joint.angle_deg:.1f}" for name, joint in
                               zip(("R", "P", "Y", "O"), binding.instrument.joints))
            lines.append(f"{binding.instrument.name}: {angles} deg")
        for index, line in enumerate(lines):
            cv2.putText(frame, line, (12, 24 + 23 * index), cv2.FONT_HERSHEY_SIMPLEX, .5, (225, 225, 225), 1,
                        cv2.LINE_AA)
        return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MOTION_SAMPLE_INPUT_PATH)
    parser.add_argument("--grasper-angles", type=float, nargs=4, metavar=("ROLL", "PITCH", "YAW", "OPENING"),
                        help="Show one supplied grasper pose instead of the sample sequence")
    parser.add_argument("--snapshot", type=Path, help="Execute all input steps, save one image and exit")
    parser.add_argument("--paused", action="store_true", help="Open the window paused")
    args = parser.parse_args()
    config = load_config(HYC_CONFIG_PATH)
    bridge = MotionBridge(Grasper(config.grasper), Scissors(config.scissors))
    sequence = load_sequence(args.input)
    if args.grasper_angles is not None:
        sequence = {"dt_s": 1 / 60, "stages": [
            {"name": "requested_pose", "steps": 180,
             "input": {"grasper": dict(zip(ANGLE_FIELDS, args.grasper_angles))}},
        ]}
    dt_s = finite_number(sequence["dt_s"], "dt_s")
    if dt_s <= 0 or not sequence["stages"]:
        parser.error("Input requires a positive dt_s and at least one stage")
    for stage in sequence["stages"]:
        if isinstance(stage["steps"], bool) or not isinstance(stage["steps"], int) or stage["steps"] <= 0:
            parser.error("Each stage requires a positive integer steps value")
        bridge.prepare(stage["input"])
    view = TeacherMotionView(bridge)
    window = "HYC Python motion | Genesis"
    if args.snapshot is None:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 960, 720)
    print("Python motion display ready. Tissue physics is skipped.", flush=True)
    step = stage_index = remaining = 0
    time_s = 0.0
    label = "initial"
    running = not args.paused
    single_step = False
    complete = False
    try:
        while True:
            if (running or single_step or args.snapshot is not None) and not complete:
                if remaining == 0:
                    if stage_index == len(sequence["stages"]):
                        complete = True
                        running = False
                        label = "complete"
                    else:
                        stage = sequence["stages"][stage_index]
                        bridge.submit(stage["input"])
                        remaining = stage["steps"]
                        label = stage["name"]
                        stage_index += 1
                        print(f"[{step:04d}] {label}", flush=True)
                if not complete:
                    bridge.step(dt_s=dt_s)
                    remaining -= 1
                    step += 1
                    time_s += dt_s
            single_step = False
            if args.snapshot is not None:
                if not complete:
                    continue
                args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(args.snapshot), view.render(label, step, time_s)):
                    raise OSError(f"Could not save snapshot to {args.snapshot}")
                print(f"Rendered {step} Python motion steps to {args.snapshot}", flush=True)
                break
            cv2.imshow(window, view.render(label, step, time_s))
            key = cv2.waitKey(max(1, round(dt_s * 1000))) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                running = not running
            elif key == ord("n"):
                running = False
                single_step = True
            elif key == ord("r"):
                bridge = MotionBridge(Grasper(config.grasper), Scissors(config.scissors))
                view.bridge = bridge
                for binding in view.nodes:
                    binding.instrument = bridge.grasper if binding.instrument.name == "grasper" else bridge.scissors
                step = stage_index = remaining = 0
                time_s = 0.0
                complete = False
                running = True
    finally:
        if args.snapshot is None:
            cv2.destroyWindow(window)
        view.view.close()


if __name__ == "__main__":
    main()
