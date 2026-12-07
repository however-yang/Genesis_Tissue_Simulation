"""旧式末端 Command：沿用老师的字段和初始目标，保留在 HYC 参数目录之外。

调用路径：末端指令/动作插值 -> Command -> SimulationInterface.step(command)。
HYC 独立关节目标使用 instruments.py 的 JointTargets/JointCommand。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    """原有末端目标；位置 cm、方向角 deg、闭合量 [0,1]。"""
    hinge: tuple[float, float, float] = (-1.4, 3.384, -2.288)
    closure: float = 0.0
    blade_center: tuple[float, float, float] = (0.2, 2.2, -0.6)
    blade_enabled: bool = True
    scissors_closure: float = 0.0
    scissors_cutting: bool = False
    scissors_pitch_deg: float = 19.9
    scissors_roll_deg: float = 0.0
    scissors_yaw_deg: float = 0.0

__all__ = ("Command",)
