"""HYC 参数集中目录；调用关系和入口见 README.md。

保持此入口轻量：这里只导出配置路径。纯器械运动不会因此导入组织网格或原生后端。
具体类型分别从 instruments、settings、scene、cuda_input 模块导入。
"""
from HYC.senario_control.parameters.paths import HYC_CONFIG_PATH, MOTION_CONFIG_PATH, SCENE_CONFIG_PATH

__all__ = ("HYC_CONFIG_PATH", "MOTION_CONFIG_PATH", "SCENE_CONFIG_PATH")
