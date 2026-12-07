"""连接老师原有 Settings 字段与 HYC 参数的兼容层，位于 HYC 参数目录之外。

老师基础物理/旧刀具默认值保留在这里；仅 HYC 新增字段引用 parameters.settings。
调用路径：parameters.scene -> 本兼容 Settings -> 原有 NativeTissue 或 HYC CUDA 参数打包。
"""
from dataclasses import dataclass

from HYC.senario_control.instrument_control.commands import Command
from HYC.senario_control.parameters.settings import HYC_DEFAULTS


@dataclass(frozen=True)
class Settings:
    """原有会话参数；HYC 扩展不改变已有构造接口、字段顺序和单位。"""
    dt: float = 1 / 30
    substeps: int = 3
    young_pa: float = 6000
    poisson: float = 0.25
    strain_damping_s: float = 0.04
    density_kg_m3: float = 1050
    jaw_length: float = 1.99
    jaw_width: float = 0.52
    jaw_open_gap: float = 1.0
    jaw_axis: tuple[float, float, float] = (0.0, -0.8, 0.6)
    jaw_normal: tuple[float, float, float] = (1.0, 0.0, 0.0)
    blade_length: float = 1.6
    blade_radius: float = 0.04
    blade_axis: tuple[float, float, float] = (2 ** -.5, 0.0, 2 ** -.5)
    start_force_n: float = 0.2
    cut_force_n: float = 0.12
    blade_drive_stiffness: float = 1200
    blade_mass_kg: float = 0.02
    blade_friction: float = 0.15
    blade_preload_n: float = 1.0
    contact_refine_passes: int = 8
    has_knife_body: bool = True
    instrument_model: str = "davinci"
    cutting_tool: str = "knife"
    scissors_jaw_stiffness: float = 150
    scissors_squeeze_cm: float = .2
    contact_model: int = 2
    # HYC 默认值来自 parameters/config.toml；这里保持兼容的平坦构造字段。
    tool_mass_kg: float = HYC_DEFAULTS.tool_mass_kg
    tool_drive_stiffness: float = HYC_DEFAULTS.tool_drive_stiffness
    tool_drive_damping: float = HYC_DEFAULTS.tool_drive_damping
    tool_travel_fraction: float = HYC_DEFAULTS.tool_travel_fraction
    jaw_mass_kg: float = HYC_DEFAULTS.jaw_mass_kg
    jaw_drive_stiffness: float = HYC_DEFAULTS.jaw_drive_stiffness
    jaw_drive_damping: float = HYC_DEFAULTS.jaw_drive_damping
    jaw_speed_cm_s: float = HYC_DEFAULTS.jaw_speed_cm_s
    jaw_opening_speed_multiplier: float = HYC_DEFAULTS.jaw_opening_speed_multiplier
    scissors_jaw_mass_kg: float = HYC_DEFAULTS.scissors_jaw_mass_kg
    contact_radius_cm: float = HYC_DEFAULTS.contact_radius_cm
    grasper_guided: bool = HYC_DEFAULTS.grasper_guided
    scissors_guided: bool = HYC_DEFAULTS.scissors_guided

__all__ = ("Command", "Settings")
