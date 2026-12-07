"""Scenario-level exports with instrument motion isolated in instrument_control."""
from importlib import import_module

from HYC.senario_control.commands import Command, Settings
from HYC.senario_control.parameters.scene import ScenarioConfig, load_config
from HYC.senario_control.cutting import scissors_settings, set_cutting
from HYC.senario_control.instrument_control.articulation import JointState, RevoluteJoint
from HYC.senario_control.parameters.instruments import InstrumentConfig, JointConfig, MotionConfig
from HYC.senario_control.instrument_control.instruments import (
    Grasper, InstrumentFeedback, InstrumentPose, JointCommand, JointTargets, Scissors,
)
from HYC.senario_control.instrument_control.joints import scissors_frame, set_grasper, set_scissors, validate_command
from HYC.senario_control.instrument_control.smoothing import Stage, interpolate, joint_transition

__all__ = (
    "Command", "Settings", "Stage", "Kidney", "set_grasper", "set_scissors", "scissors_frame", "set_cutting",
    "scissors_settings", "validate_command", "kidney_stages", "interpolate", "stage_start", "drive_command",
    "Grasper", "Scissors", "RevoluteJoint", "JointState", "JointConfig", "InstrumentConfig", "ScenarioConfig",
    "MotionConfig", "InstrumentPose", "InstrumentFeedback", "JointCommand", "JointTargets", "load_config",
    "joint_transition",
    "input_motion", "InputContext", "InputReceipt",
)


def __getattr__(name):
    # Python imports the parent package first. Delay tissue-related exports so importing instrument_control
    # does not pull in the tissue grid or native observation types through the parent's convenience exports.
    if name in ("Kidney", "kidney_stages"):
        return getattr(import_module(".kidney", __name__), name)
    if name in ("stage_start", "drive_command"):
        return getattr(import_module(".motion_feedback", __name__), name)
    if name in ("input_motion", "InputContext", "InputReceipt"):
        return getattr(import_module(".instrument_driver", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
