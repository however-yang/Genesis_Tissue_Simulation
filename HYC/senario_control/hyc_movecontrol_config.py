"""兼容入口：Python CUDA 参数协议已迁移到 parameters/cuda_input.py。

旧 imports -> 同一 SceneInput/build_scene_input -> scene-input.bin -> 独立 CUDA 程序。
结构字段、校验和打包逻辑只在新目录定义。
"""
from HYC.senario_control.parameters.cuda_input import (
    F, I, V3, V4, Pair3, SceneBackInput, SceneInput, SceneInstrumentInput, SceneJointInput,
    build_scene_input,
)

__all__ = ("F", "I", "V3", "V4", "Pair3", "SceneJointInput", "SceneBackInput",
           "SceneInstrumentInput", "SceneInput", "build_scene_input")
