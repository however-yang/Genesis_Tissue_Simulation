"""Reuse the teacher's render input types without opening a native physics session.

The copied rendering and visual_surface modules import these shared records here.
HYC adapters can populate the same Observation and Surface types later.
"""
from HYC.teacher_dependencies.endoscopic_tissue.native_backend import Observation, Settings, Surface

__all__ = ("Observation", "Settings", "Surface")


def load_parameters(path=None):
    """HYC 组织适配入口读取同一 config.toml；此函数不创建 DLL/物理会话。"""
    from HYC.senario_control.parameters.scene import load_config
    return load_config(path)


__all__ += ("load_parameters",)
