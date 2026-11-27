"""读取唯一 HYC 数值文件，并为自定义 TOML 提供覆盖合并。

调用路径：config.toml -> 本模块 -> instruments/scene/settings -> 各运行入口。
这里不导入组织、DLL 或 CUDA；旧文件路径由 paths.py 转向同一文件。
"""
from copy import deepcopy
import tomllib

from HYC.senario_control.parameters import paths

_SECTIONS = {"scene", "hyc", "joint_defaults", "instrument_defaults", "joints",
             "grasper", "scissors", "external_scene", "physics"}


def _read(path):
    with path.open("rb") as source:
        values = tomllib.load(source)
    unknown = set(values) - _SECTIONS
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
    return values


def merge_sections(base, overrides):
    """合并嵌套小节；保留两把器械独立的覆盖，不修改调用方的数据。"""
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_sections(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def read_config_document(path=None):
    """每次加载都读取当前文件；自定义场景只覆盖其提供的字段。"""
    default_path = paths.HYC_CONFIG_PATH.resolve()
    defaults = _read(default_path)
    if path is None:
        return defaults
    selected = paths.resolve_config_path(path)
    if selected == default_path:
        return defaults
    return merge_sections(defaults, _read(selected))
