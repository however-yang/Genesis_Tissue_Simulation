"""兼容入口：场景参数已集中到 parameters/scene.py。

旧调用 config.load_config -> parameters.scene.load_config -> resolve_settings
-> SimulationInterface / HYC CUDA 参数打包；本文件不再定义参数。
"""
from HYC.senario_control.parameters.scene import ScenarioConfig, load_config, resolve_settings
from HYC.senario_control.parameters.instruments import InstrumentConfig, grasper_config, scissors_config, update_instrument

__all__ = ("ScenarioConfig", "load_config", "resolve_settings", "InstrumentConfig",
           "grasper_config", "scissors_config", "update_instrument")
