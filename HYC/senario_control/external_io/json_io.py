"""严格 JSON 读写及通用输出转换；不读取 GPU、不执行运动或组织步进。"""
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from HYC.senario_control.external_io.paths import resolve_input_path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def decode_json(text):
    """Decode JSON text using the same strict rules as file input."""
    if not isinstance(text, str):
        raise ValueError("JSON input must be text")
    return json.loads(text.lstrip("\ufeff"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def read_json(path):
    """接受 UTF-8/BOM 文件，拒绝重复字段及 NaN/Infinity。"""
    with resolve_input_path(path).open(encoding="utf-8-sig") as source:
        return decode_json(source.read())


def to_json_value(value):
    """转成独立 JSON 数据；支持 CPU NumPy 数组/标量及 dataclass（如 Observation）。"""
    if is_dataclass(value) and not isinstance(value, type):
        return to_json_value(asdict(value))
    if isinstance(value, np.ndarray):
        return to_json_value(value.tolist())
    if isinstance(value, np.generic):
        return to_json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Output mappings must have string keys")
        return {key: to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported external output type: {type(value).__name__}")


def write_json(path, value):
    """先检查全部数据，再原子替换输出文件；非法输出不覆盖已有记录。"""
    text = json.dumps(to_json_value(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                                         dir=target.parent, prefix=target.name + ".", suffix=".tmp") as output:
            temporary = Path(output.name)
            output.write(text)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
