"""外部运动输入协议与校验：外部字典/JSON -> MotionBridge.prepare。

只校验、归一化数据；不改变器械、不推进时间、不加载组织或 DLL。
目标角范围来自调用方提供的器械配置，不在 I/O 层定义默认参数。
"""
from collections.abc import Mapping
from math import isfinite
from numbers import Real

import numpy as np

ANGLE_FIELDS = ("roll_deg", "pitch_deg", "yaw_deg", "opening_deg")
BASE_FIELDS = ("base_position_cm", "base_quaternion_xyzw")
VELOCITY_FIELDS = ("linear_velocity_cm_s", "angular_velocity_deg_s")


def finite_number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def finite_vector(value, size, name):
    if (not isinstance(value, (list, tuple, np.ndarray))
            or isinstance(value, np.ndarray) and value.ndim != 1 or len(value) != size):
        raise ValueError(f"{name} must contain {size} finite numbers")
    return tuple(finite_number(coordinate, name) for coordinate in value)


def normalize_motion_input(payload, *, instruments=None, configs=None):
    """返回独立的规范化输入；可传 {grasper:实例, scissors:实例} 校验关节范围。"""
    if instruments is not None:
        if configs is not None:
            raise ValueError("Pass either instruments or configs for joint limits")
        configs = {name: instrument.config for name, instrument in instruments.items()}
    if not isinstance(payload, Mapping) or any(not isinstance(field, str) for field in payload):
        raise ValueError("Input must be a mapping with string field names")
    unknown = set(payload) - {"grasper", "scissors", "is_cutting"}
    if unknown:
        raise ValueError(f"Unknown input fields: {sorted(unknown)}")
    normalized = {}
    if "is_cutting" in payload:
        if not isinstance(payload["is_cutting"], bool):
            raise ValueError("is_cutting must be a boolean")
        normalized["is_cutting"] = payload["is_cutting"]
    for name in ("grasper", "scissors"):
        if name not in payload:
            continue
        section = payload[name]
        if not isinstance(section, Mapping) or any(not isinstance(field, str) for field in section):
            raise ValueError(f"{name} must be a mapping with string field names")
        unknown = set(section) - set(ANGLE_FIELDS + BASE_FIELDS + VELOCITY_FIELDS)
        if unknown:
            raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")
        for pose_field, velocity_field in zip(BASE_FIELDS, VELOCITY_FIELDS):
            if pose_field in section and velocity_field in section:
                raise ValueError(f"Choose either {pose_field} or {velocity_field} for {name}")
        output = {}
        for field in BASE_FIELDS + VELOCITY_FIELDS:
            if field not in section:
                continue
            size = 4 if field == "base_quaternion_xyzw" else 3
            vector = finite_vector(section[field], size, f"{name}.{field}")
            if field == "base_quaternion_xyzw":
                scale = max(abs(coordinate) for coordinate in vector)
                if scale == 0:
                    raise ValueError(f"{name}.{field} must have a nonzero norm")
                quaternion = np.array(vector) / scale
                vector = tuple(quaternion / np.linalg.norm(quaternion))
            output[field] = vector
        for field in ANGLE_FIELDS:
            if field in section:
                angle = finite_number(section[field], f"{name}.{field}")
                if configs is not None:
                    joint = getattr(configs[name], field.removesuffix("_deg"))
                    if not joint.lower_deg - 1e-9 <= angle <= joint.upper_deg + 1e-9:
                        raise ValueError(f"{name}.{field} must be in [{joint.lower_deg}, {joint.upper_deg}] degrees")
                output[field] = angle
        normalized[name] = output
    return normalized
