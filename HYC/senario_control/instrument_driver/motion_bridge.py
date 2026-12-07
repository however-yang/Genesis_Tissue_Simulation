"""Update existing instruments once for each externally supplied timestep.

The caller owns instrument creation, configuration, time and scheduling. Position and linear velocity use
centimetres, angular coordinates and velocity use degrees, and dt_s uses seconds. Velocity vectors use world axes.
"""
from math import isfinite

import numpy as np
from scipy.spatial.transform import Rotation

from HYC.senario_control.instrument_control.instruments import Grasper, Scissors


# 兼容原有公共导入；输入协议和输出格式统一由 external_io 管理。
from HYC.senario_control.external_io.motion_input import (
    ANGLE_FIELDS, BASE_FIELDS, VELOCITY_FIELDS, finite_number, finite_vector, normalize_motion_input,
)
from HYC.senario_control.external_io.motion_output import build_motion_snapshot
from HYC.senario_control.instrument_driver.input import InputContext, input_motion


class MotionBridge:
    """Drive caller-owned instruments without constructing them or maintaining a simulation clock.

    submit stages input only. step consumes pose/angle updates and advances exactly one supplied dt_s.
    Linear and angular velocity commands persist until replaced or set to zero. Absolute pose input cancels
    the corresponding velocity command. snapshot returns detached JSON-compatible motion state.
    """

    def __init__(self, grasper: Grasper, scissors: Scissors):
        if not isinstance(grasper, Grasper) or not isinstance(scissors, Scissors):
            raise ValueError("Pass an existing Grasper and Scissors instance")
        self.grasper = grasper
        self.scissors = scissors
        self.input_context = InputContext({"grasper": grasper.config, "scissors": scissors.config})

    def prepare(self, payload):
        """外部 I/O 校验后合并待执行命令；此处只管理驱动的持续命令状态。"""
        commands, cutting, _ = self.input_context.preview(payload)
        return commands, cutting

    def submit(self, payload):
        """Stage valid input; existing instrument coordinates remain unchanged until step."""
        return input_motion(self, payload)

    def capture_motion(self):
        """Checkpoint caller-owned state before a frame, without evaluating FK."""
        return tuple((instrument.base.copy(), tuple((joint.angle_deg, joint.target_deg, joint.velocity_deg_s)
                     for joint in instrument.joints), instrument.feedback)
                     for instrument in (self.grasper, self.scissors)), self.scissors.is_cutting

    def restore_motion(self, state):
        """Restore a pre-frame Python checkpoint; this never rolls back native physics."""
        instruments, cutting = state
        for instrument, (base, joints, feedback) in zip((self.grasper, self.scissors), instruments):
            instrument.base[:] = base
            for joint, values in zip(instrument.joints, joints):
                joint.angle_deg, joint.target_deg, joint.velocity_deg_s = values
            instrument.feedback = feedback
        self.scissors.set_cutting(cutting)

    def step(self, payload=None, *, dt_s: float):
        """Update both instruments once using the caller's timestep, with no internal loop or clock."""
        pending, motion = self.input_context.snapshot(), self.capture_motion()
        try:
            self.apply_inputs(payload, dt_s=dt_s, consume=False)
            self.grasper.advance(dt_s)
            self.scissors.advance(dt_s)
            result = self.snapshot()
            self.input_context.consume()
            return result
        except Exception:
            self.restore_motion(motion)
            self.input_context.restore(pending)
            raise

    def apply_inputs(self, payload=None, *, dt_s: float, consume=True):
        """Consume input and integrate the commanded base without advancing joint coordinates.

        A coupled physics session calls this once per outer frame, then advances its
        joints in native substeps. Motion-only callers continue to use step().
        """
        dt_s = finite_number(dt_s, "dt_s")
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        pending, motion = self.input_context.snapshot(), self.capture_motion()
        try:
            if payload is not None:
                input_motion(self, payload)
            self._apply_pending(dt_s)
            if consume:
                self.input_context.consume()
        except Exception:
            self.restore_motion(motion)
            self.input_context.restore(pending)
            raise

    def _apply_pending(self, dt_s):
        commands = self.input_context.pending_snapshot
        cutting = commands.get("is_cutting")
        prepared = []
        for name, instrument in (("grasper", self.grasper), ("scissors", self.scissors)):
            section = commands[name]
            targets = {field: section[field] for field in ANGLE_FIELDS if field in section}
            if not any(field in section for field in BASE_FIELDS + VELOCITY_FIELDS):
                prepared.append((instrument, None, None, targets))
                continue
            position = np.array(section.get("base_position_cm", instrument.base[:3, 3]), dtype=float)
            rotation = (Rotation.from_quat(section["base_quaternion_xyzw"]) if "base_quaternion_xyzw" in section
                        else Rotation.from_matrix(instrument.base[:3, :3]))
            with np.errstate(over="ignore", invalid="ignore"):
                position += np.array(section.get("linear_velocity_cm_s", (0, 0, 0))) * dt_s
                turn = np.radians(np.array(section.get("angular_velocity_deg_s", (0, 0, 0)))) * dt_s
            if not np.isfinite(position).all() or not np.isfinite(turn).all() or not isfinite(float(np.linalg.norm(turn))):
                raise ValueError(f"{name} motion over dt_s must remain finite")
            # World-frame angular velocity acts on the left of the current rotation.
            rotation = Rotation.from_rotvec(turn) * rotation
            prepared.append((instrument, position, rotation.as_quat(), targets))
        # Both pose updates are calculated and validated before either caller-owned instance changes.
        for instrument, position, quaternion, targets in prepared:
            if position is not None:
                instrument.set_base_pose(position, quaternion)
            instrument.set_joint_targets(**targets)
        if cutting is not None:
            self.scissors.set_cutting(cutting)

    def snapshot(self):
        """通过 external_io 读取统一运动输出，不推进器械。"""
        self.input_context.require_open()
        return build_motion_snapshot(self.grasper, self.scissors)

    def close(self):
        """Invalidate input handles, without changing caller-owned instruments."""
        self.input_context.close()
