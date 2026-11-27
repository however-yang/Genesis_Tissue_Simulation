"""运动输出适配：器械实例 -> JSON 兼容快照，不推进器械或物理。

调用路径：MotionBridge.snapshot -> 本模块 -> 外部场景显示/结果保存。
这里输出控制角与运动学变换；真实组织反馈由调用方另行提供给通用 JSON 输出。
"""
from dataclasses import asdict
from scipy.spatial.transform import Rotation

from HYC.senario_control.external_io.motion_input import ANGLE_FIELDS, finite_number


def build_motion_snapshot(grasper, scissors):
    result = {"is_cutting": scissors.is_cutting}
    for name, instrument in (("grasper", grasper), ("scissors", scissors)):
        pose = instrument.pose()
        result[name] = {
            "base_transform": instrument.base.tolist(),
            "base_quaternion_xyzw": Rotation.from_matrix(instrument.base[:3, :3]).as_quat().tolist(),
            "joints": {field.removesuffix("_deg"): asdict(joint.state)
                       for field, joint in zip(ANGLE_FIELDS, instrument.joints)},
            "gap_cm": float(pose.gap_cm),
            "transforms": {field: getattr(pose, field).tolist()
                           for field in ("shaft", "roll", "pitch", "yaw", "upper_jaw", "lower_jaw")},
            "shaft_start_cm": pose.shaft_start_cm.tolist(),
            "shaft_end_cm": pose.shaft_end_cm.tolist(),
        }
    return result


def build_recording(state, *, step, time_s, frames, history_limit_frames=None):
    """统一场景录制的元数据；时间和步数来自调用方，不在 I/O 内部计时。"""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    time_s = finite_number(time_s, "time_s")
    if time_s < 0:
        raise ValueError("time_s must be non-negative")
    from HYC.senario_control.external_io.json_io import to_json_value
    result = {"time_s": time_s, "step": step, "state": state, "frames": list(frames)}
    if history_limit_frames is not None:
        if isinstance(history_limit_frames, bool) or not isinstance(history_limit_frames, int) or history_limit_frames <= 0:
            raise ValueError("history_limit_frames must be a positive integer")
        result["history_limit_frames"] = history_limit_frames
    return to_json_value(result)
