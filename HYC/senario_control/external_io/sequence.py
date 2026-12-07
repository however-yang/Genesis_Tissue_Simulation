"""外部轨迹文件入口：JSON -> 校验的 dt_s/stages -> 调用方调度 MotionBridge。"""
from collections.abc import Mapping
from copy import deepcopy

from HYC.senario_control.external_io.json_io import read_json
from HYC.senario_control.external_io.motion_input import finite_number, normalize_motion_input
from HYC.senario_control.external_io.paths import MOTION_SAMPLE_INPUT_PATH


def validate_sequence(value, *, instruments=None, configs=None):
    if not isinstance(value, Mapping) or set(value) != {"dt_s", "stages"}:
        raise ValueError("Sequence must contain only dt_s and stages")
    dt_s = finite_number(value["dt_s"], "dt_s")
    if dt_s <= 0:
        raise ValueError("dt_s must be positive")
    if not isinstance(value["stages"], list):
        raise ValueError("stages must be a list")
    stages = []
    for index, stage in enumerate(value["stages"]):
        if not isinstance(stage, Mapping) or set(stage) != {"name", "steps", "input"}:
            raise ValueError(f"Stage {index} must contain name, steps and input")
        if not isinstance(stage["name"], str) or not stage["name"].strip():
            raise ValueError(f"Stage {index} needs a nonempty name")
        if isinstance(stage["steps"], bool) or not isinstance(stage["steps"], int) or stage["steps"] <= 0:
            raise ValueError(f"Stage {index} steps must be a positive integer")
        normalize_motion_input(stage["input"], instruments=instruments, configs=configs)
        # 保留原始输入值；实际归一化仅在驱动消费输入时做一次。
        stages.append(deepcopy(dict(stage)))
    return {"dt_s": dt_s, "stages": stages}


def load_sequence(path=MOTION_SAMPLE_INPUT_PATH, *, instruments=None, configs=None):
    return validate_sequence(read_json(path), instruments=instruments, configs=configs)
