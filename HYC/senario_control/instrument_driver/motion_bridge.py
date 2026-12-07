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
        self._commands = {"grasper": {}, "scissors": {}}
        self._cutting = None

    def prepare(self, payload):
        """外部 I/O 校验后合并待执行命令；此处只管理驱动的持续命令状态。"""
        normalized = normalize_motion_input(payload, instruments={"grasper": self.grasper, "scissors": self.scissors})
        commands = {name: dict(section) for name, section in self._commands.items()}
        for name in ("grasper", "scissors"):
            section = normalized.get(name, {})
            for pose_field, velocity_field in zip(BASE_FIELDS, VELOCITY_FIELDS):
                if pose_field in section:
                    commands[name].pop(velocity_field, None)
                if velocity_field in section:
                    commands[name].pop(pose_field, None)
            commands[name].update(section)
        return commands, normalized.get("is_cutting", self._cutting)

    def submit(self, payload):
        """Stage valid input; existing instrument coordinates remain unchanged until step."""
        self._commands, self._cutting = self.prepare(payload)

    def step(self, payload=None, *, dt_s: float):
        """Update both instruments once using the caller's timestep, with no internal loop or clock."""
        self.apply_inputs(payload, dt_s=dt_s)
        self.grasper.advance(dt_s)
        self.scissors.advance(dt_s)
        return self.snapshot()

    def apply_inputs(self, payload=None, *, dt_s: float):
        """Consume input and integrate the commanded base without advancing joint coordinates.

        A coupled physics session calls this once per outer frame, then advances its
        joints in native substeps. Motion-only callers continue to use step().
        """
        dt_s = finite_number(dt_s, "dt_s")
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        commands, cutting = self.prepare({} if payload is None else payload)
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
        self._commands = {name: {field: value for field, value in section.items() if field in VELOCITY_FIELDS}
                          for name, section in commands.items()}
        self._cutting = None

    def snapshot(self):
        """通过 external_io 读取统一运动输出，不推进器械。"""
        return build_motion_snapshot(self.grasper, self.scissors)
