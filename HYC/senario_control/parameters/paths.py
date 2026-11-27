"""配置文件路径的唯一入口，兼容迁移前传给 load_config 的路径。

调用方：external_scene、teacher_scene、run_inputs、prepare_cuda_movecontrol。
旧路径只在加载器中映射；HYC 数值仅保存在 config.toml，没有副本。
"""
from pathlib import Path
from HYC.paths import resolve_hyc_path

PARAMETER_ROOT = Path(__file__).resolve().parent
HYC_CONFIG_PATH = PARAMETER_ROOT / "config.toml"
# 兼容名称；外部运动、组织和 CUDA 入口都使用同一文件。
MOTION_CONFIG_PATH = HYC_CONFIG_PATH
SCENE_CONFIG_PATH = HYC_CONFIG_PATH
SCENARIO_ROOT = PARAMETER_ROOT.parent
_LEGACY_CONFIG_PATHS = {
    SCENARIO_ROOT / "configs" / "kidney.toml": HYC_CONFIG_PATH,
    SCENARIO_ROOT / "instrument_control" / "configs" / "instruments.toml": HYC_CONFIG_PATH,
    PARAMETER_ROOT / "configs" / "kidney.toml": HYC_CONFIG_PATH,
    PARAMETER_ROOT / "configs" / "instruments.toml": HYC_CONFIG_PATH,
}


def resolve_config_path(path: str | Path) -> Path:
    """旧配置文件名称映射到唯一文件；自定义 TOML 仍按其实际路径读取。"""
    resolved = resolve_hyc_path(path)
    return _LEGACY_CONFIG_PATHS.get(resolved, resolved)
