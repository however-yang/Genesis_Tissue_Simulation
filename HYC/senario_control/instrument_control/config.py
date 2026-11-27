"""兼容入口：关节/器械参数已迁移到 parameters/instruments.py。

articulation、instruments 和外部旧 imports -> 此入口 -> 同一配置类型及加载器。
纯运动加载器仍只接受两把器械的配置，不加载组织或 DLL。
"""
from HYC.senario_control.parameters.instruments import (
    InstrumentConfig, JointConfig, MotionConfig, grasper_config, load_config,
    scissors_config, update_instrument,
)

__all__ = ("JointConfig", "InstrumentConfig", "MotionConfig", "grasper_config",
           "scissors_config", "update_instrument", "load_config")
