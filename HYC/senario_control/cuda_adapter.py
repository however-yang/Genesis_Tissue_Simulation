"""Bridge the new instrument instances to the existing process-global CUDA session.

Only endpoint position, orientation, gap and collision proxies are sent through the current native structures.
Intermediate wrist transforms remain available to callers for rendering and future articulated physics.
"""
import ctypes as ct
from dataclasses import fields, replace

import numpy as np

from HYC.teacher_dependencies.endoscopic_tissue.grid import METERS_PER_UNIT
from HYC.teacher_dependencies.endoscopic_tissue.native_backend import Grasper, NativeTissue, ScissorsBack, ScissorsControl, V3
from HYC.senario_control.instrument_control.instruments import JointCommand
from HYC.senario_control.parameters.settings import HYCSettings, load_hyc_settings


class CudaJointAdapter(NativeTissue):
    """Reuse the native session while accepting prescribed wrist-chain poses.

    Native mechanics solve translation, gap, contact and fracture. Wrist rotation is prescribed by forward
    kinematics; intermediate wrist-link inertias and motor torques require a further native extension.
    The scissors shaft/wrist collision proxy remains one capsule along the current tip axis.
    """

    def __init__(self, grid, settings, dll_path, *, config, initial_command):
        self.joint_config = config
        # 同一配置快照 -> 组织接口；显式运行 Settings 的覆盖优先。
        defaults = load_hyc_settings()
        self.hyc_settings = HYCSettings(**{
            field.name: getattr(settings, field.name, getattr(defaults, field.name))
            for field in fields(HYCSettings)
        })
        # 旧组织 DLL 没有速度倍率设置接口，避免文件修改后被静默忽略。
        if not np.isclose(self.hyc_settings.jaw_opening_speed_multiplier, 4.0):
            raise ValueError("The current tissue DLL fixes jaw_opening_speed_multiplier at 4; "
                             "other values are supported only by the HYC CUDA path")
        if not np.isclose(config.scissors.jaw_length_cm, 1.305):
            raise ValueError("The loaded 179 blades require jaw_length_cm=1.305")
        source_max_gap = 2 * 1.305 * np.sin(1.39626 / 2)
        if config.scissors.max_gap_cm > source_max_gap + 1e-6:
            raise ValueError("Scissors maximum gap exceeds the loaded blade model's opening limit")
        super().__init__(grid, settings, dll_path, initial_command=initial_command)

    def check(self, name, *args):
        """将旧会话支持的 HYC 参数映射到原生接口，不修改老师的初始化代码。"""
        hyc = self.hyc_settings
        if name == "LCS_SetToolDynamics":
            args = (hyc.tool_mass_kg, hyc.tool_drive_stiffness, hyc.tool_drive_damping,
                    self.grid.spacing * hyc.tool_travel_fraction)
        elif name == "LCS_SetJawDynamics":
            args = (hyc.jaw_mass_kg, hyc.jaw_drive_stiffness, hyc.jaw_drive_damping, hyc.jaw_speed_cm_s)
        elif name == "LCS_SetInstrumentControl":
            args = (int(hyc.grasper_guided),)
        elif name == "LCS_SetContactModel":
            args = (*args[:-1], hyc.contact_radius_cm)
        elif name == "LCS_SetScissors":
            # 旧末端模式和关节模式共同应用同一速度/质量/导向配置。
            control = ScissorsControl.from_buffer_copy(ct.cast(args[0], ct.POINTER(ScissorsControl)).contents)
            control.jaw_speed = hyc.jaw_speed_cm_s
            control.jaw_mass = hyc.scissors_jaw_mass_kg
            control.guided = int(hyc.scissors_guided)
            args = (ct.byref(control),)
        return super().check(name, *args)

    def initialize(self):
        """在父类上传原生几何、启用剪刀之前，先应用场景中的器械尺寸。"""
        # NativeTissue.__init__ 已加载模型，并通过 self.initialize() 调用此钩子。
        # 修改本地几何后，父类只在启用剪刀前设置一次腕部；失败清理仍由父类负责。
        config = self.joint_config
        self.grasper_geometry = replace(self.grasper_geometry, shaft_length=config.grasper.shaft_length_cm)
        if self.scissors_geometry is not None:
            jaws = replace(self.scissors_geometry.jaws, shaft_length=config.scissors.shaft_length_cm)
            self.scissors_geometry = replace(self.scissors_geometry, jaws=jaws)
        super().initialize()

    def limit_joint_command(self, command: JointCommand, observation):
        """Bound the articulated scissors drive offset while translating all of its links together."""
        travel = command.scissors.yaw[:3, 3] - observation.blade[:3]
        limit = self.settings.blade_preload_n / (self.settings.blade_drive_stiffness * METERS_PER_UNIT)
        distance = np.linalg.norm(travel)
        center = observation.blade[:3] + travel * min(1, limit / max(distance, 1e-12))
        return replace(command, scissors=command.scissors.translated(center - command.scissors.yaw[:3, 3]))

    def command(self, command):
        """Send either a legacy end-effector command or a new articulated command to CUDA."""
        if not isinstance(command, JointCommand):
            return super().command(command)
        settings = self.settings
        for pose in (command.grasper, command.scissors):
            matrices = (pose.shaft, pose.roll, pose.pitch, pose.yaw, pose.upper_jaw, pose.lower_jaw)
            if any(matrix.shape != (4, 4) or not np.isfinite(matrix).all() for matrix in matrices):
                raise ValueError("Instrument transforms must be finite 4x4 matrices")
            if any(not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
                   or np.linalg.det(matrix[:3, :3]) < 0 for matrix in matrices):
                raise ValueError("Instrument rotation matrices must be right-handed and orthonormal")
            if not np.isfinite(pose.gap_cm) or pose.gap_cm < 0:
                raise ValueError("Instrument gap must be finite and non-negative")
        grasper = command.grasper
        geometry = self.grasper_geometry
        axis, normal = grasper.yaw[:3, 0], grasper.yaw[:3, 1]
        hinge = grasper.yaw[:3, 3]
        max_gap = self.joint_config.grasper.max_gap_cm
        if grasper.gap_cm > max_gap + 1e-6:
            raise ValueError("Grasper gap exceeds its configured maximum")
        # The native grasper carries separate shaft endpoints and the distal jaw frame
        tool = Grasper(
            V3(*grasper.shaft_start_cm), V3(*grasper.shaft_end_cm), geometry.shaft_radius,
            V3(*hinge), V3(*axis), V3(*(hinge + settings.jaw_length / 2 * axis)), V3(*normal),
            settings.jaw_width / 2, settings.jaw_length, grasper.gap_cm,
            float(np.clip(1 - grasper.gap_cm / max_gap, 0, 1)),
        )
        self.check("LCS_SetGraspTool", ct.byref(tool))
        scissors = command.scissors
        geometry = self.scissors_geometry
        max_gap = self.joint_config.scissors.max_gap_cm
        if scissors.gap_cm > max_gap + 1e-6:
            raise ValueError("Scissors gap exceeds its configured maximum")
        backs = tuple(ScissorsBack(*(V3(*vector) for vector in box.reshape(4, 3))) for box in geometry.backs)
        # Geometry and gaps use centimetres; external newton thresholds are converted to native force units
        control = ScissorsControl(
            V3(*scissors.yaw[:3, 3]), V3(*scissors.yaw[:3, 0]), V3(*scissors.yaw[:3, 1]),
            *(V3(*vector) for vector in geometry.edges.reshape(4, 3)),
            geometry.jaws.length, scissors.gap_cm, max_gap, self.hyc_settings.jaw_speed_cm_s,
            settings.start_force_n / METERS_PER_UNIT, settings.cut_force_n / METERS_PER_UNIT,
            settings.blade_drive_stiffness, settings.blade_mass_kg, settings.blade_friction,
            self.hyc_settings.scissors_jaw_mass_kg, settings.scissors_jaw_stiffness,
            1, int(command.is_cutting), int(self.hyc_settings.scissors_guided),
            *backs, 1, settings.scissors_squeeze_cm,
        )
        self.check("LCS_SetScissors", ct.byref(control))
