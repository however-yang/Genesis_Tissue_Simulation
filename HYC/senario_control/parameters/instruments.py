"""HYC 关节、器械尺寸和初始位姿的唯一 Python 定义。

调用路径：config.toml -> load_config -> MotionConfig -> Grasper/Scissors
-> MotionBridge.step -> advance/pose；场景加载器 scene.py 也复用这些定义。
运行时角度属于 instrument_control 的器械实例，本文件只保存配置和校验。
"""
from dataclasses import dataclass, replace
from math import asin, degrees, radians, sin
from pathlib import Path

import numpy as np

from HYC.senario_control.parameters.document import read_config_document
from HYC.senario_control.parameters.settings import HYCSettings, settings_from_document

_DEFAULT_DOCUMENT = read_config_document()
_JOINT_DEFAULTS = _DEFAULT_DOCUMENT["joint_defaults"]
_INSTRUMENT_DEFAULTS = _DEFAULT_DOCUMENT["instrument_defaults"]


@dataclass(frozen=True)
class JointConfig:
    """A revolute control coordinate in its parent's native centimetre frame.

    Axis is normalized when constructing a joint. Angles use degrees and speed uses degrees per second.
    Opening denotes the full included angle between the two jaws.
    """
    axis: tuple[float, float, float]
    origin_cm: tuple[float, float, float] = tuple(_JOINT_DEFAULTS["origin_cm"])
    lower_deg: float = _JOINT_DEFAULTS["lower_deg"]
    upper_deg: float = _JOINT_DEFAULTS["upper_deg"]
    initial_deg: float = _JOINT_DEFAULTS["initial_deg"]
    max_speed_deg_s: float = _JOINT_DEFAULTS["max_speed_deg_s"]

    def __post_init__(self):
        for vector in (self.axis, self.origin_cm):
            if len(vector) != 3 or not np.isfinite(vector).all():
                raise ValueError("Joint axis and origin require three finite coordinates")
        values = (self.lower_deg, self.upper_deg, self.initial_deg, self.max_speed_deg_s)
        if not np.isfinite(values).all() or not self.lower_deg <= self.initial_deg <= self.upper_deg:
            raise ValueError("Joint initial angle must lie within finite limits")
        if np.linalg.norm(self.axis) < 1e-12 or self.max_speed_deg_s <= 0:
            raise ValueError("Joint axis must be nonzero and angular speed must be positive")


@dataclass(frozen=True)
class InstrumentConfig:
    """A Roll -> Pitch -> Yaw chain with a coupled opening coordinate at the Yaw pivot.

    At zero wrist angles the native local X axis points toward the tip and Y is the opening direction.
    Base position locates the Roll pivot. Base quaternion uses world-frame (x,y,z,w) order.
    """
    roll: JointConfig
    pitch: JointConfig
    yaw: JointConfig
    opening: JointConfig
    jaw_length_cm: float
    max_gap_cm: float
    shaft_length_cm: float
    base_position_cm: tuple[float, float, float] = tuple(_INSTRUMENT_DEFAULTS["base_position_cm"])
    base_quaternion_xyzw: tuple[float, float, float, float] = tuple(_INSTRUMENT_DEFAULTS["base_quaternion_xyzw"])

    def __post_init__(self):
        if len(self.base_position_cm) != 3 or not np.isfinite(self.base_position_cm).all():
            raise ValueError("Base position needs three finite coordinates")
        quaternion = self.base_quaternion_xyzw
        if len(quaternion) != 4 or not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) < 1e-12:
            raise ValueError("Base quaternion needs four finite coordinates and a nonzero norm")
        if not np.isfinite((self.jaw_length_cm, self.max_gap_cm, self.shaft_length_cm)).all():
            raise ValueError("Instrument dimensions must be finite")
        if min(self.jaw_length_cm, self.max_gap_cm, self.shaft_length_cm) <= 0:
            raise ValueError("Instrument dimensions must be positive")
        if not 0 <= self.opening.lower_deg <= self.opening.upper_deg < 180:
            raise ValueError("Opening angle limits must lie within [0,180) degrees")
        if np.linalg.norm(self.opening.origin_cm) > 1e-9:
            raise ValueError("Opening and Yaw must share the final joint pivot")
        opening_axis = np.array(self.opening.axis) / np.linalg.norm(self.opening.axis)
        if not np.allclose(opening_axis, (0, 0, 1)):
            raise ValueError("The current blade geometry requires local +Z as its opening axis")
        required_gap = 2 * self.jaw_length_cm * sin(np.radians(self.opening.upper_deg) / 2)
        # Both jaw tips must fit inside the configured gap at the largest included angle
        if required_gap > self.max_gap_cm + 1e-6 or self.max_gap_cm > 1.9 * self.jaw_length_cm:
            raise ValueError("Opening angle limits and maximum gap are inconsistent")


def grasper_config():
    """无文件参数的器械构造也读取同一个配置，不再使用一套内置数值。"""
    return load_config().grasper


def scissors_config():
    """剪刀参数来自统一文件；间隙从配置中的开合上限推导。"""
    return load_config().scissors


@dataclass(frozen=True)
class ExternalSceneConfig:
    """外部测试台自身的布局与采样设置，也来自统一文件。"""
    dt_s: float
    parallel_base_positions_cm: tuple[tuple[float, float, float], tuple[float, float, float]]
    parallel_base_quaternion_xyzw: tuple[float, float, float, float]

    def __post_init__(self):
        if not np.isfinite(self.dt_s) or self.dt_s <= 0:
            raise ValueError("External scene timestep must be finite and positive")
        positions = np.asarray(self.parallel_base_positions_cm)
        if positions.shape != (2, 3) or not np.isfinite(positions).all():
            raise ValueError("External layout needs two finite base positions")
        quaternion = self.parallel_base_quaternion_xyzw
        if len(quaternion) != 4 or not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) < 1e-12:
            raise ValueError("External layout quaternion must be finite and nonzero")


@dataclass(frozen=True)
class MotionConfig:
    """Group both instruments' geometry and motion limits independently of a scene or solver."""
    grasper: InstrumentConfig
    scissors: InstrumentConfig
    hyc: HYCSettings | None = None
    scene: str | None = None
    external_scene: ExternalSceneConfig | None = None


def update_instrument(default: InstrumentConfig, values):
    """Apply a parsed instrument section to a typed configuration, rejecting unknown fields."""
    remaining = dict(values)
    joints = {}
    for name in ("roll", "pitch", "yaw", "opening"):
        section = dict(remaining.pop(name, {}))
        for key in ("axis", "origin_cm"):
            if key in section:
                section[key] = tuple(section[key])
        default_joint = {"roll": default.roll, "pitch": default.pitch, "yaw": default.yaw,
                         "opening": default.opening}[name]
        joints[name] = replace(default_joint, **section)
    for key in ("base_position_cm", "base_quaternion_xyzw"):
        if key in remaining:
            remaining[key] = tuple(remaining[key])
    return replace(default, **remaining, **joints)


def _instrument_from_document(values, instrument_name):
    dimensions = dict(values["instrument_defaults"])
    dimensions.update(values[instrument_name])
    joints = {}
    for name in ("roll", "pitch", "yaw", "opening"):
        shared = dict(values["joints"][name])
        overrides = dict(dimensions.pop(name, {}))
        joint_values = dict(values["joint_defaults"])
        joint_values.update(shared)
        joint_values.update(overrides)
        if name == "opening":
            if "upper_deg" not in shared and "upper_deg" not in overrides:
                joint_values["upper_deg"] = 2 * degrees(asin(dimensions["max_gap_cm"] /
                                                            (2 * dimensions["jaw_length_cm"])))
            if "max_gap_cm" not in dimensions:
                dimensions["max_gap_cm"] = 2 * dimensions["jaw_length_cm"] * sin(radians(joint_values["upper_deg"]) / 2)
        for key in ("axis", "origin_cm"):
            joint_values[key] = tuple(joint_values[key])
        joints[name] = JointConfig(**joint_values)
    for key in ("base_position_cm", "base_quaternion_xyzw"):
        dimensions[key] = tuple(dimensions[key])
    return InstrumentConfig(**dimensions, **joints)


def motion_from_document(values):
    """组织加载与运动加载复用同一份快照，不分别读取/维护数值。"""
    unknown = set(values["joints"]) - {"roll", "pitch", "yaw", "opening"}
    if unknown:
        raise ValueError(f"Unknown shared joints: {sorted(unknown)}")
    external = dict(values["external_scene"])
    external["parallel_base_positions_cm"] = tuple(tuple(position) for position in external["parallel_base_positions_cm"])
    external["parallel_base_quaternion_xyzw"] = tuple(values["instrument_defaults"]["base_quaternion_xyzw"])
    return MotionConfig(_instrument_from_document(values, "grasper"), _instrument_from_document(values, "scissors"),
                        settings_from_document(values), values["scene"], ExternalSceneConfig(**external))


def load_config(path: str | Path | None = None):
    """读取统一配置的运动部分；不创建组织或原生会话。自定义文件是同一默认配置的覆盖。"""
    return motion_from_document(read_config_document(path))
