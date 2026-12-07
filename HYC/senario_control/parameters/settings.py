"""仅定义 HYC 新增的可配置参数，不复制老师的基础物理设置。

调用路径：config.toml [hyc] -> HYC_DEFAULTS -> 外部 commands.Settings 的 HYC 扩展字段 ->
scene.resolve_settings -> cuda_input.build_scene_input -> 独立 HYC CUDA 程序。
组织材料、帧步长、旧刀具参数和旧 DLL 固定值仍由目录外的兼容层管理。
"""
from dataclasses import dataclass
from HYC.senario_control.parameters.document import read_config_document

_DEFAULTS = read_config_document()["hyc"]


@dataclass(frozen=True)
class HYCSettings:
    """HYC 配置扩展：质量 kg、速度 cm/s，刚度/阻尼沿用原生单位。"""
    # 夹爪平移 -> CUDA InstrumentConfig.translation。
    tool_mass_kg: float = _DEFAULTS["tool_mass_kg"]
    tool_drive_stiffness: float = _DEFAULTS["tool_drive_stiffness"]
    tool_drive_damping: float = _DEFAULTS["tool_drive_damping"]
    tool_travel_fraction: float = _DEFAULTS["tool_travel_fraction"]
    # 夹爪开合 -> CUDA InstrumentConfig.opening。
    jaw_mass_kg: float = _DEFAULTS["jaw_mass_kg"]
    jaw_drive_stiffness: float = _DEFAULTS["jaw_drive_stiffness"]
    jaw_drive_damping: float = _DEFAULTS["jaw_drive_damping"]
    jaw_speed_cm_s: float = _DEFAULTS["jaw_speed_cm_s"]
    jaw_opening_speed_multiplier: float = _DEFAULTS["jaw_opening_speed_multiplier"]
    # 剪刀开合质量、接触半径与两把器械导向 -> CUDA 参数包。
    scissors_jaw_mass_kg: float = _DEFAULTS["scissors_jaw_mass_kg"]
    contact_radius_cm: float = _DEFAULTS["contact_radius_cm"]
    grasper_guided: bool = _DEFAULTS["grasper_guided"]
    scissors_guided: bool = _DEFAULTS["scissors_guided"]


HYC_DEFAULTS = HYCSettings()


def settings_from_document(values):
    """从同一份解析快照创建 HYC 设置，供运动/组织/CUDA 共用。"""
    return HYCSettings(**values["hyc"])


def load_hyc_settings(path=None):
    return settings_from_document(read_config_document(path))


__all__ = ("HYCSettings", "HYC_DEFAULTS", "load_hyc_settings")
