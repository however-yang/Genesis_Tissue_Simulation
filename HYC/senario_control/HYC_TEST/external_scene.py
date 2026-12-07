"""Inspect caller-driven instrument motion in an interactive three-dimensional test bench.

The scene owns configuration, a fixed timestep, input scheduling and visualization. Every motion update goes through
MotionBridge. World coordinates use centimetres. The visible target and floor are reference geometry without physics.
"""
import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox
from mpl_toolkits.mplot3d.art3d import Line3D, Poly3DCollection
import numpy as np

from HYC.teacher_dependencies.endoscopic_tissue.instrument_geometry import GrasperGeometry, load_davinci_wrist, load_grasper, load_scissors
from HYC.senario_control.instrument_control import Grasper, Scissors, load_config
from HYC.senario_control.instrument_driver import MotionBridge
from HYC.senario_control.external_io.motion_input import ANGLE_FIELDS, finite_number
from HYC.senario_control.parameters import HYC_CONFIG_PATH
from HYC.senario_control.external_io import build_recording, load_sequence, write_json
from HYC.senario_control.external_io.paths import EXTERNAL_SCENE_INPUT_PATH, EXTERNAL_SCENE_OUTPUT_PATH


@dataclass
class WristView:
    vertices: np.ndarray
    faces: np.ndarray
    surface: Poly3DCollection


@dataclass
class InstrumentView:
    instrument: Grasper | Scissors
    geometry: GrasperGeometry
    shaft: Line3D
    wrist: Line3D
    wrist_parts: tuple[WristView, WristView, WristView]
    jaws: tuple[Poly3DCollection, Poly3DCollection]
    axes: tuple[Line3D, Line3D, Line3D]
    trail: Line3D
    tips: deque[np.ndarray]


class ExternalScene:
    """Display existing motion interfaces with manual controls and external JSON playback."""

    def __init__(self, config, sequence, *, dt_s=None, output=None, native_layout=False):
        self.config = config
        self.sequence = sequence
        self.layout = config.external_scene if config.external_scene is not None else load_config().external_scene
        self.dt_s = finite_number(self.layout.dt_s if dt_s is None else dt_s, "dt_s")
        if self.dt_s <= 0:
            raise ValueError("dt_s must be positive")
        self.output = EXTERNAL_SCENE_OUTPUT_PATH if output is None else output
        self.native_layout = native_layout
        self.selected = "grasper"
        self.running = False
        self.playback = False
        self.stage_index = 0
        self.stage_remaining = 0
        self.step_count = 0
        self.time_s = 0.0
        self.history = deque(maxlen=1800)
        self.syncing = False
        self.bridge = None
        self.views = ()
        self.reset_motion()

        self.figure = plt.figure(figsize=(15, 9))
        self.figure.canvas.manager.set_window_title("HYC Python Motion - External Scene")
        self.figure.text(.035, .95, "HYC / PYTHON MOTION TEST BENCH", fontsize=19, weight="bold")
        self.figure.text(.035, .915, "Drag to orbit | Scroll to zoom | World XYZ in cm | RGB = local XYZ")
        self.axes = self.figure.add_axes((.02, .23, .64, .65), projection="3d")
        self.axes.set_xlabel("X / cm")
        self.axes.set_ylabel("Y / cm")
        self.axes.set_zlabel("Z / cm")
        self.axes.view_init(elev=24, azim=-55)
        self.draw_reference()
        geometries = (load_grasper(config.grasper.jaw_length_cm, .52), load_scissors().jaws)
        wrist_meshes = load_davinci_wrist()
        views = []
        for instrument, geometry, color in zip((self.bridge.grasper, self.bridge.scissors), geometries,
                                               ("#1976b9", "#df7732")):
            shaft, = self.axes.plot([], [], [], color="#697787", linewidth=7)
            wrist, = self.axes.plot([], [], [], "o-", color=color, linewidth=5, markersize=5,
                                    label=instrument.name.capitalize())
            # The imported meshes share the zero-angle jaw frame; each rotates in its own joint frame
            pitch_origin = np.array(instrument.config.pitch.origin_cm)
            yaw_origin = np.array(instrument.config.yaw.origin_cm)
            wrist_parts = []
            for mesh, offset, part_color in zip(wrist_meshes, (pitch_origin + yaw_origin, yaw_origin, np.zeros(3)),
                                                ("#8d9baa", "#b2bdc7", "#596b7b")):
                surface = Poly3DCollection([], facecolor=part_color, edgecolor="none")
                self.axes.add_collection3d(surface)
                wrist_parts.append(WristView(mesh.vertices + offset, mesh.faces, surface))
            jaws = tuple(Poly3DCollection([], facecolor=color, edgecolor="none", alpha=.95) for _ in range(2))
            for jaw in jaws:
                self.axes.add_collection3d(jaw)
            triad = tuple(self.axes.plot([], [], [], color=axis_color, linewidth=2)[0]
                          for axis_color in ("#dc3e3e", "#269b50", "#3069dc"))
            trail, = self.axes.plot([], [], [], color=color, alpha=.4, linewidth=1)
            views.append(InstrumentView(instrument, geometry, shaft, wrist, tuple(wrist_parts), jaws,
                                        triad, trail, deque(maxlen=240)))
        self.views = tuple(views)
        self.axes.legend(loc="upper left")
        self.status = self.figure.text(.035, .07, "", family="monospace", fontsize=10)
        self.message = self.figure.text(.035, .035, "Ready. Set targets, then press Step or Run.", fontsize=10)
        self.figure.text(.71, .9, "MANUAL INPUT", fontsize=13, weight="bold")
        self.radio = RadioButtons(self.figure.add_axes((.71, .81, .23, .075)), ("grasper", "scissors"))
        self.radio.on_clicked(self.select_instrument)
        self.sliders = []
        for index, (field, joint) in enumerate(zip(ANGLE_FIELDS, self.bridge.grasper.joints)):
            slider = Slider(self.figure.add_axes((.77, .755 - index * .055, .14, .025)),
                            field.removesuffix("_deg"), joint.config.lower_deg, joint.config.upper_deg,
                            valinit=joint.target_deg, valfmt="%1.2f deg")
            slider.on_changed(self.apply_joint_targets)
            self.sliders.append(slider)
        self.figure.text(.71, .52, "World velocities (comma-separated XYZ)", fontsize=10)
        self.linear = TextBox(self.figure.add_axes((.79, .47, .16, .032)), "cm/s  ", initial="0, 0, 0")
        self.angular = TextBox(self.figure.add_axes((.79, .42, .16, .032)), "deg/s  ", initial="0, 0, 0")
        self.position = TextBox(self.figure.add_axes((.79, .315, .16, .032)), "XYZ cm  ")
        self.buttons = []
        controls = (
            ((.71, .365, .24, .035), "Apply velocities", self.apply_velocities),
            ((.71, .265, .24, .035), "Set base position", self.apply_position),
            ((.04, .18, .09, .045), "Run / Pause", self.toggle_running),
            ((.145, .18, .075, .045), "Step", self.single_step),
            ((.235, .18, .12, .045), "Replay JSON", self.start_playback),
            ((.37, .18, .09, .045), "Stop motion", self.stop_motion),
            ((.475, .18, .075, .045), "Reset", self.reset),
            ((.565, .18, .075, .045), "Fit view", self.fit_view),
            ((.71, .18, .11, .045), "Save JSON", self.save),
            ((.84, .18, .11, .045), "Cut flag", self.toggle_cutting),
        )
        for rectangle, label, callback in controls:
            button = Button(self.figure.add_axes(rectangle), label)
            button.on_clicked(callback)
            self.buttons.append(button)
        self.sync_controls()
        self.update_display()
        self.fit_view()
        self.timer = self.figure.canvas.new_timer(interval=33)
        self.timer.add_callback(self.tick)
        self.figure.canvas.mpl_connect("close_event", self.close)
        self.figure.canvas.mpl_connect("scroll_event", self.zoom_view)

    def reset_motion(self):
        if self.bridge is not None:
            self.bridge.close()
        grasper, scissors = Grasper(self.config.grasper), Scissors(self.config.scissors)
        if not self.native_layout:
            grasper.set_base_pose(self.layout.parallel_base_positions_cm[0], self.layout.parallel_base_quaternion_xyzw)
            scissors.set_base_pose(self.layout.parallel_base_positions_cm[1], self.layout.parallel_base_quaternion_xyzw)
        self.bridge = MotionBridge(grasper, scissors)
        for view, instrument in zip(self.views, (grasper, scissors)):
            view.instrument = instrument
            view.tips.clear()
        self.running = self.playback = False
        self.stage_index = self.stage_remaining = self.step_count = 0
        self.time_s = 0.0
        self.history.clear()

    def draw_reference(self):
        floor = np.array(((-9, -6, 0), (5, -6, 0), (5, 6, 0), (-9, 6, 0)))
        self.axes.add_collection3d(Poly3DCollection([floor], facecolor="#dce6ec", alpha=.2))
        for coordinate in range(-6, 7, 2):
            self.axes.plot((-9, 5), (coordinate, coordinate), (0, 0), color="#c2cdd5", linewidth=.5)
        for coordinate in range(-8, 6, 2):
            self.axes.plot((coordinate, coordinate), (-6, 6), (0, 0), color="#c2cdd5", linewidth=.5)
        angle = np.linspace(0, 2 * np.pi, 80)
        self.axes.plot(2.0 + .8 * np.cos(angle), .8 * np.sin(angle), np.full_like(angle, 2),
                       "--", color="#71936b", linewidth=1.5)
        self.axes.text(2, 0, 2.2, "Reference ring", color="#54724e", fontsize=8)

    def select_instrument(self, name):
        self.selected = name
        self.sync_controls()

    def sync_controls(self):
        instrument = self.bridge.grasper if self.selected == "grasper" else self.bridge.scissors
        self.syncing = True
        for slider, joint in zip(self.sliders, instrument.joints):
            slider.valmin, slider.valmax = joint.config.lower_deg, joint.config.upper_deg
            slider.ax.set_xlim(slider.valmin, slider.valmax)
            slider.set_val(joint.target_deg)
        self.position.set_val(", ".join(f"{coordinate:.3f}" for coordinate in instrument.base[:3, 3]))
        self.linear.set_val("0, 0, 0")
        self.angular.set_val("0, 0, 0")
        self.syncing = False

    def apply_joint_targets(self, value):
        if self.syncing:
            return
        self.playback = False
        self.bridge.submit({self.selected: dict(zip(ANGLE_FIELDS, (slider.val for slider in self.sliders)))})
        self.message.set_text("Targets staged. Step or Run advances the configured joint speed limits.")
        self.figure.canvas.draw_idle()

    def apply_velocities(self, event=None):
        try:
            linear = [float(value.strip()) for value in self.linear.text.split(",")]
            angular = [float(value.strip()) for value in self.angular.text.split(",")]
            self.bridge.submit({self.selected: {"linear_velocity_cm_s": linear, "angular_velocity_deg_s": angular}})
        except ValueError as error:
            self.message.set_text(f"Input rejected: {error}")
        else:
            self.playback = False
            self.message.set_text("Velocities staged in world axes. Press Step or Run.")
        self.figure.canvas.draw_idle()

    def apply_position(self, event=None):
        try:
            position = [float(value.strip()) for value in self.position.text.split(",")]
            self.bridge.submit({self.selected: {"base_position_cm": position}})
        except ValueError as error:
            self.message.set_text(f"Input rejected: {error}")
        else:
            self.playback = False
            self.message.set_text("Base position staged. Press Step or Run.")
        self.figure.canvas.draw_idle()

    def toggle_running(self, event=None):
        self.running = not self.running
        self.message.set_text("Running with fixed external timesteps." if self.running else "Paused.")
        self.figure.canvas.draw_idle()

    def single_step(self, event=None):
        self.running = False
        self.advance()

    def advance(self, *, draw=True):
        dt_s = self.dt_s
        try:
            if self.playback:
                if self.stage_remaining == 0:
                    if self.stage_index == len(self.sequence["stages"]):
                        self.stop_motion()
                        self.message.set_text("Replay complete. Save JSON to inspect the recorded frames.")
                        return
                    stage = self.sequence["stages"][self.stage_index]
                    self.bridge.submit(stage["input"])
                    self.stage_remaining = stage["steps"]
                    self.stage_index += 1
                    self.message.set_text(f"Replay stage {self.stage_index}: {stage['name']}")
                dt_s = self.sequence["dt_s"]
            frame = self.bridge.step(dt_s=dt_s)
        except ValueError as error:
            self.running = self.playback = False
            self.message.set_text(f"Motion paused: {error}")
            self.figure.canvas.draw_idle()
            return
        self.step_count += 1
        self.time_s += dt_s
        self.history.append({"step": self.step_count, "time_s": self.time_s, "dt_s": dt_s, "state": frame})
        if self.playback:
            self.stage_remaining -= 1
        if draw:
            self.update_display()

    def tick(self):
        if self.running:
            self.advance()

    def start_playback(self, event=None):
        self.reset()
        self.playback = self.running = True
        self.message.set_text("Playing the external JSON sequence.")
        self.figure.canvas.draw_idle()

    def stop_motion(self, event=None):
        self.running = self.playback = False
        payload = {}
        for instrument in (self.bridge.grasper, self.bridge.scissors):
            section = dict(zip(ANGLE_FIELDS, (joint.angle_deg for joint in instrument.joints)))
            section.update(linear_velocity_cm_s=(0, 0, 0), angular_velocity_deg_s=(0, 0, 0))
            payload[instrument.name] = section
        self.bridge.submit(payload)
        self.sync_controls()
        self.message.set_text("Stopped. Current joint angles are staged as hold targets.")
        self.figure.canvas.draw_idle()

    def reset(self, event=None):
        self.reset_motion()
        self.sync_controls()
        self.update_display()
        self.fit_view()
        self.message.set_text("Reset to the configured initial motion state.")

    def toggle_cutting(self, event=None):
        self.playback = False
        pending = self.bridge.input_context.pending_snapshot.get("is_cutting", self.bridge.scissors.is_cutting)
        self.bridge.submit({"is_cutting": not pending})
        self.message.set_text("Cut flag staged for the next step. The ring is a visual reference only.")
        self.figure.canvas.draw_idle()

    def update_display(self):
        lines = [f"Step {self.step_count:5d} | t = {self.time_s:7.3f} s "
                 f"| cutting flag = {self.bridge.scissors.is_cutting}"]
        for view in self.views:
            pose = view.instrument.pose()
            shaft = np.stack((pose.shaft_start_cm, pose.shaft_end_cm))
            view.shaft.set_data_3d(*shaft.T)
            wrist = np.stack((pose.roll[:3, 3], pose.pitch[:3, 3], pose.yaw[:3, 3]))
            view.wrist.set_data_3d(*wrist.T)
            for part, transform in zip(view.wrist_parts, (pose.roll, pose.pitch, pose.yaw)):
                world = part.vertices @ transform[:3, :3].T + transform[:3, 3]
                part.surface.set_verts(world[part.faces])
            for artist, vertices, faces, transform in zip(view.jaws, view.geometry.vertices, view.geometry.faces,
                                                           (pose.upper_jaw, pose.lower_jaw)):
                vertices = vertices * (view.instrument.config.jaw_length_cm / view.geometry.length)
                world = vertices @ transform[:3, :3].T + transform[:3, 3]
                artist.set_verts(world[faces])
            for axis_index, artist in enumerate(view.axes):
                endpoints = np.stack((pose.yaw[:3, 3], pose.yaw[:3, 3] + .7 * pose.yaw[:3, axis_index]))
                artist.set_data_3d(*endpoints.T)
            view.tips.append(pose.yaw[:3, 3].copy())
            view.trail.set_data_3d(*np.stack(view.tips).T)
            angles = ", ".join(f"{name} {joint.angle_deg:.1f}->{joint.target_deg:.1f}" for name, joint in
                               zip(("R", "P", "Y", "O"), view.instrument.joints))
            lines.append(f"{view.instrument.name:8s} | {angles} deg | gap {pose.gap_cm:.3f} cm")
        self.status.set_text("\n".join(lines))
        self.figure.canvas.draw_idle()

    def fit_view(self, event=None):
        points = []
        for view in self.views:
            pose = view.instrument.pose()
            points.extend((pose.shaft_start_cm, pose.shaft_end_cm, pose.yaw[:3, 3]))
            for part, transform in zip(view.wrist_parts, (pose.roll, pose.pitch, pose.yaw)):
                points.extend(part.vertices @ transform[:3, :3].T + transform[:3, 3])
            for vertices, transform in zip(view.geometry.vertices, (pose.upper_jaw, pose.lower_jaw)):
                vertices = vertices * (view.instrument.config.jaw_length_cm / view.geometry.length)
                points.extend(vertices @ transform[:3, :3].T + transform[:3, 3])
        points = np.stack(points)
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) / 2
        half = max(np.max(high - low) * .6, 2)
        self.axes.set_xlim(center[0] - half, center[0] + half)
        self.axes.set_ylim(center[1] - half, center[1] + half)
        self.axes.set_zlim(center[2] - half, center[2] + half)
        self.axes.set_box_aspect((1, 1, 1))
        self.figure.canvas.draw_idle()

    def zoom_view(self, event):
        if event.inaxes is self.axes:
            scale = np.exp(-.15 * event.step)
            for limits, setter in ((self.axes.get_xlim(), self.axes.set_xlim),
                                   (self.axes.get_ylim(), self.axes.set_ylim),
                                   (self.axes.get_zlim(), self.axes.set_zlim)):
                center = (limits[0] + limits[1]) / 2
                half = (limits[1] - limits[0]) * scale / 2
                setter(center - half, center + half)
            self.figure.canvas.draw_idle()

    def save(self, event=None):
        try:
            result = build_recording(self.bridge.snapshot(), step=self.step_count, time_s=self.time_s,
                                     frames=self.history, history_limit_frames=self.history.maxlen)
            write_json(self.output, result)
        except (OSError, ValueError, TypeError) as error:
            self.message.set_text(f"Save failed: {error}")
        else:
            self.message.set_text(f"Saved {len(self.history)} frames to {self.output.name}")
        self.figure.canvas.draw_idle()

    def close(self, event=None):
        self.running = False
        self.timer.stop()
        self.bridge.close()

    def show(self):
        self.timer.start()
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=HYC_CONFIG_PATH)
    parser.add_argument("--input", type=Path, default=EXTERNAL_SCENE_INPUT_PATH)
    parser.add_argument("--dt", type=float, default=None, help="Override config.toml external_scene.dt_s")
    parser.add_argument("--output", type=Path, help="JSON export path")
    parser.add_argument("--native-layout", action="store_true", help="Keep the base poses from the motion config")
    parser.add_argument("--snapshot", type=Path, help="Save a preview image and exit")
    args = parser.parse_args()
    sequence = load_sequence(args.input)
    dt_s = finite_number(sequence["dt_s"], "sequence.dt_s")
    if dt_s <= 0 or not sequence["stages"]:
        parser.error("The sequence requires a positive dt_s and at least one stage")
    for stage in sequence["stages"]:
        if isinstance(stage["steps"], bool) or not isinstance(stage["steps"], int) or stage["steps"] <= 0:
            parser.error("Each sequence stage requires a positive integer steps value")
    scene = ExternalScene(load_config(args.config), sequence, dt_s=args.dt, output=args.output,
                          native_layout=args.native_layout)
    if args.snapshot is not None:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        scene.figure.savefig(args.snapshot, dpi=120)
        plt.close(scene.figure)
    else:
        scene.show()


if __name__ == "__main__":
    main()
