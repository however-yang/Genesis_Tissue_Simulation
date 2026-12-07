"""Control fracture permission and provide the demonstrated scissors physical defaults.

Jaw opening and fracture permission are separate inputs. The native solver uses contact, compression and squeeze
to decide when tissue fractures; this module supplies control data and parameters.
"""
from dataclasses import replace

from HYC.senario_control.commands import Settings
from HYC.senario_control.instrument_control.commands import Command
from HYC.senario_control.instrument_control.joints import validate_command


def set_cutting(command: Command, *, is_cutting: bool):
    """Return a command with scissors fracture enabled or disabled.

    Blade closure is controlled separately in joints. Actual fracture depends on contact, load and tissue squeeze
    in the native solver; the switch permits cutting rather than forcing a cut.
    """
    target = replace(command, scissors_cutting=is_cutting)
    validate_command(target)
    return target


def scissors_settings():
    """原有剪刀场景预设，保留在 HYC 参数目录之外。"""
    # 沿用原有演示的夹持方向、子步数、驱动预载和开合刚度。
    return Settings(substeps=3, cutting_tool="scissors", jaw_axis=(.6, -.8, 0), jaw_normal=(0, 0, 1),
                    blade_preload_n=5.0, scissors_jaw_stiffness=2500)
