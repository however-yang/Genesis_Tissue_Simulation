"""HYC 场景参数加载与唯一的物理参数解析规则。

调用路径一：config.toml -> load_config/resolve_settings -> SimulationInterface。
调用路径二：同一配置 -> HYC_TEST.prepare_cuda_movecontrol -> cuda_input.build_scene_input
-> scene-input.bin -> 独立 HYC CUDA 程序。
显式 Settings 与 [physics] 互斥；老师基础设置/预设仅引用目录外兼容层，不在这里定义。
"""
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from HYC.senario_control.commands import Settings
from HYC.senario_control.cutting import scissors_settings
from HYC.senario_control.parameters.instruments import InstrumentConfig, motion_from_document
from HYC.senario_control.parameters.document import read_config_document
from HYC.senario_control.parameters.settings import HYCSettings, load_hyc_settings


@dataclass(frozen=True)
class ScenarioConfig:
    """Bind the two instrument configurations to a scene and optional physical settings."""
    scene: str
    grasper: InstrumentConfig
    scissors: InstrumentConfig
    physics: Settings | None = None
    hyc: HYCSettings | None = None


def load_config(path: str | Path | None = None):
    """Read a TOML file with scene, grasper, scissors and optional physical settings.

    Missing instrument fields retain the matching defaults. Physical settings retain native parameter conventions.
    A pure motion TOML is also accepted, using the default kidney scene and scene-specific physics.
    """
    values = read_config_document(path)
    motion = motion_from_document(values)
    physics = None
    if "physics" in values:
        section = dict(values["physics"])
        unknown = set(section) - {item.name for item in fields(Settings)}
        if unknown:
            raise ValueError(f"Unknown physical settings: {sorted(unknown)}")
        for key in ("jaw_axis", "jaw_normal", "blade_axis"):
            if key in section:
                section[key] = tuple(section[key])
        overrides = asdict(motion.hyc)
        overrides.update(section)
        physics = replace(scissors_settings(), **overrides)
    return ScenarioConfig(
        scene=motion.scene,
        grasper=motion.grasper,
        scissors=motion.scissors,
        physics=physics,
        hyc=motion.hyc,
    )


def resolve_settings(config: ScenarioConfig, *, scene=None, settings=None):
    """为场景模拟器和 HYC CUDA 使用同一套物理参数解析规则。"""
    # 显式 settings 与文件中的 [physics] 不能同时提供，避免参数来源歧义。
    if settings is not None and config.physics is not None:
        raise ValueError("Supply physical settings through either settings or config.physics")
    if scene is None:
        from HYC.teacher_dependencies.endoscopic_tissue.scenario import SCISSORS_SCENES
        try:
            scene = SCISSORS_SCENES[config.scene]
        except KeyError as error:
            raise ValueError(f"Unknown scissors scene: {config.scene}") from error
    # 优先取唯一的显式输入；没有提供物理参数时，才采用该场景的已有默认设置。
    resolved = settings if settings is not None else config.physics
    if resolved is None:
        hyc = config.hyc if config.hyc is not None else load_hyc_settings()
        resolved = replace(scissors_settings(), young_pa=scene.young_pa, contact_model=scene.contact_model, **asdict(hyc))
    # 夹口长度和最大间隙统一服从器械配置，避免物理设置与模型尺寸各取一份值。
    return replace(resolved, jaw_length=config.grasper.jaw_length_cm, jaw_open_gap=config.grasper.max_gap_cm)
