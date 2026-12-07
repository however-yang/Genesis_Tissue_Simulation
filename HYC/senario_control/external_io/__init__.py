"""HYC 外部输入输出公共入口；参数配置和运动/物理执行由各自模块负责。"""
from HYC.senario_control.external_io.json_io import read_json, to_json_value, write_json
from HYC.senario_control.external_io.motion_input import normalize_motion_input
from HYC.senario_control.external_io.motion_output import build_motion_snapshot, build_recording
from HYC.senario_control.external_io.sequence import load_sequence, validate_sequence

__all__ = ("read_json", "write_json", "to_json_value", "normalize_motion_input",
           "build_motion_snapshot", "build_recording", "load_sequence", "validate_sequence")
