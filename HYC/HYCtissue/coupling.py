"""One session for HYC CUDA control, native tissue physics and render feedback."""
import ctypes as ct
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from HYC.teacher_dependencies.endoscopic_tissue.native_backend import Observation, Surface, NativeTissue
from HYC.teacher_dependencies.endoscopic_tissue.scenario import SCISSORS_SCENES
from HYC.senario_control.cuda_adapter import CudaJointAdapter
from HYC.senario_control.instrument_control.instruments import Grasper, Scissors, JointCommand
from HYC.senario_control.instrument_control.joints import scissors_frame
from HYC.senario_control.instrument_control.smoothing import interpolate
from HYC.senario_control.instrument_driver.motion_bridge import MotionBridge
from HYC.senario_control.instrument_driver.input import input_motion
from HYC.senario_control.motion_feedback import stage_start
from HYC.senario_control.parameters.scene import load_config, resolve_settings
from HYC.senario_control.parameters.cuda_input import build_scene_input
from HYC.senario_control.kidney import KIDNEY, kidney_stages


DEFAULT_DLL = Path(__file__).parent / 'native/bin/LiverCudaSim.dll'
F = ct.c_float


class HycCommand(ct.Structure):
    _fields_ = [('base_position', F * 3), ('base_quaternion', F * 4), ('target_deg', F * 4), ('cutting', ct.c_int)]


class HycInstrumentFeedback(ct.Structure):
    _fields_ = [('angle_deg', F * 4), ('target_deg', F * 4), ('velocity_deg_s', F * 4),
                ('base', F * 16), ('commanded', (F * 16) * 6), ('actual', (F * 16) * 6),
                ('commanded_gap', F), ('actual_gap', F), ('drive_target', F * 3), ('actual_hinge', F * 3)]


class HycFeedback(ct.Structure):
    _fields_ = [('abi_version', ct.c_uint32), ('substeps', ct.c_uint32), ('time_s', F), ('error', ct.c_int),
                ('instruments', HycInstrumentFeedback * 2)]


assert ct.sizeof(HycCommand) == 48
assert ct.sizeof(HycFeedback) == 1840


@dataclass(frozen=True)
class ToolState:
    name: str
    angles_deg: np.ndarray
    targets_deg: np.ndarray
    velocities_deg_s: np.ndarray
    base: np.ndarray
    commanded: np.ndarray
    actual: np.ndarray
    commanded_gap_cm: float
    actual_gap_cm: float
    drive_target_cm: np.ndarray
    actual_hinge_cm: np.ndarray


@dataclass(frozen=True)
class CoupledFrame:
    step: int
    time_s: float
    stage: str
    native_substeps: int
    controls: tuple[ToolState, ToolState]
    observation: Observation
    surface: Surface | None


def instrument_commands(instruments):
    commands = (HycCommand * 2)()
    for index, instrument in enumerate(instruments):
        command = commands[index]
        command.base_position[:] = instrument.base[:3, 3]
        command.base_quaternion[:] = Rotation.from_matrix(instrument.base[:3, :3]).as_quat()
        command.target_deg[:] = [joint.target_deg for joint in instrument.joints]
        command.cutting = int(index == 1 and instrument.is_cutting)
        values = (*command.base_position, *command.base_quaternion, *command.target_deg)
        if not all(isfinite(value) for value in values):
            raise ValueError('HYC command must remain finite after conversion to native float32')
    return commands


class HycTissueBackend(CudaJointAdapter):
    """Extend the existing tissue lifetime with HYC targets and native substep control."""

    def __init__(self, grid, settings, config, instruments, dll_path):
        self.instruments = instruments
        self.hyc_initialized = False
        self.frame_started = False
        super().__init__(grid, settings, dll_path, config=config,
                         initial_command=JointCommand(instruments[0].pose(), instruments[1].pose(), False))

    def command(self, command):
        if self.hyc_initialized:
            raise RuntimeError('Use step_hyc: HYC targets are advanced inside native physical substeps')
        # The original initial setup uploads collision geometry and enables scissors.
        super().command(command)
        for name, signature, result in (
            ('LCS_HYC_AbiVersion', (), ct.c_int),
            ('LCS_HYC_CommandSize', (), ct.c_int),
            ('LCS_HYC_FeedbackSize', (), ct.c_int),
            ('LCS_HYC_Init', (ct.c_void_p, ct.c_int, ct.c_void_p, F), ct.c_int),
            ('LCS_HYC_Submit', (ct.c_void_p,), ct.c_int),
            ('LCS_HYC_Read', (ct.c_void_p,), ct.c_int),
        ):
            function = self.dll[name]
            function.argtypes, function.restype = signature, result
            self.functions[name] = function
        if (self.functions['LCS_HYC_AbiVersion']() != 1
                or self.functions['LCS_HYC_CommandSize']() != ct.sizeof(HycCommand)
                or self.functions['LCS_HYC_FeedbackSize']() != ct.sizeof(HycFeedback)):
            raise RuntimeError('The loaded HYC tissue DLL has an incompatible runtime ABI')
        scene = build_scene_input(self.joint_config, self.settings, grid_spacing_cm=self.grid.spacing)
        for index, instrument in enumerate(self.instruments):
            scene.instruments[index].base_position_cm[:] = instrument.base[:3, 3]
            scene.instruments[index].base_quaternion_xyzw[:] = Rotation.from_matrix(instrument.base[:3, :3]).as_quat()
            for target, joint in zip(scene.instruments[index].joints, instrument.joints):
                target.initial_deg = joint.angle_deg
        commands = instrument_commands(self.instruments)
        preload_cm = self.settings.blade_preload_n / (self.settings.blade_drive_stiffness * .01)
        self.check('LCS_HYC_Init', ct.byref(scene), ct.sizeof(scene), commands, preload_cm)
        self.hyc_initialized = True

    def controls(self):
        result = HycFeedback()
        self.check('LCS_HYC_Read', ct.byref(result))
        if result.abi_version != 1 or result.error != 0:
            raise RuntimeError('Invalid HYC runtime feedback')
        states = []
        for name, data in zip(('grasper', 'scissors'), result.instruments):
            base = np.ctypeslib.as_array(data.base).reshape(4, 4).copy()
            commanded = np.ctypeslib.as_array(data.commanded).reshape(6, 4, 4).copy()
            actual = np.ctypeslib.as_array(data.actual).reshape(6, 4, 4).copy()
            angles = np.ctypeslib.as_array(data.angle_deg).copy()
            targets = np.ctypeslib.as_array(data.target_deg).copy()
            velocities = np.ctypeslib.as_array(data.velocity_deg_s).copy()
            if not all(np.isfinite(array).all() for array in (base, commanded, actual, angles, targets, velocities)):
                raise RuntimeError('Non-finite HYC feedback; session stopped')
            states.append(ToolState(name, angles, targets, velocities, base, commanded, actual,
                                   data.commanded_gap, data.actual_gap,
                                   np.ctypeslib.as_array(data.drive_target).copy(),
                                   np.ctypeslib.as_array(data.actual_hinge).copy()))
        return (states[0], states[1]), result.substeps

    def step_hyc(self, commands):
        if self.closed:
            raise RuntimeError('HYC tissue session is closed')
        self.frame_started = False
        self.check('LCS_HYC_Submit', commands)
        try:
            ramp = min(1.0, (self.tick + 1) * self.settings.dt / .5)
            self.check('LCS_SetGravity', 0, -9.81 / .01 * ramp, 0)
            self.frame_started = True
            self.check('LCS_Step', self.settings.dt)
            self.check('LCS_Finalize')
            if self.settings.contact_refine_passes:
                self.check('LCS_RefineContactSurface', self.settings.contact_refine_passes)
            self.tick += 1
            observation = self.observe()
            controls, substeps = self.controls()
        except Exception:
            self.close()
            raise
        return observation, controls, substeps


class CoupledSession:
    """Own one tissue and HYC CUDA session; Python never advances joint angles."""

    def __init__(self, scene=None, *, config=None, settings=None, dll_path=DEFAULT_DLL):
        self.configured_pose = config is not None
        self.config = load_config(config) if config is None or isinstance(config, (str, Path)) else config
        selected = self.config.scene if scene is None else scene
        self.config = replace(self.config, scene=selected)
        self.scene = SCISSORS_SCENES[selected]
        if selected == 'kidney':
            self.scene = replace(self.scene, shape=KIDNEY, stages=kidney_stages())
        self.settings = resolve_settings(self.config, scene=self.scene, settings=settings)
        if self.settings.contact_model not in (1, 2):
            raise ValueError('HYC scissors coupling requires native unified contact_model 1 or 2')
        self.dll_path = Path(dll_path)
        self.native = None
        self._open()

    def _open(self):
        if not self.dll_path.is_file():
            raise FileNotFoundError(f'Build the integrated DLL first; see HYC/README.md: {self.dll_path}')
        self.grasper, self.scissors = Grasper(self.config.grasper), Scissors(self.config.scissors)
        if not self.configured_pose:
            initial = self.scene.stages[0].command
            axis, normal = np.array(self.settings.jaw_axis), np.array(self.settings.jaw_normal)
            self.grasper.align_hinge_pose(initial.hinge, np.column_stack((axis, normal, np.cross(axis, normal))),
                                         self.config.grasper.max_gap_cm * (1 - initial.closure))
            axis, normal = scissors_frame(initial.scissors_pitch_deg, initial.scissors_roll_deg, initial.scissors_yaw_deg)
            self.scissors.align_hinge_pose(initial.blade_center, np.column_stack((axis, normal, np.cross(axis, normal))),
                                          self.config.scissors.max_gap_cm * (1 - initial.scissors_closure))
        grid = self.scene.build_grid(self.settings.density_kg_m3)
        self.native = HycTissueBackend(grid, self.settings, self.config, (self.grasper, self.scissors), self.dll_path)
        try:
            observation = self.native.observe()
            controls, self.initial_substeps = self.native.controls()
            self._sync(controls, observation)
            self.driver = MotionBridge(self.grasper, self.scissors)
            self.step_count = 0
            self.frame = CoupledFrame(0, 0.0, 'initial', self.initial_substeps, controls, observation, self.native.surface())
        except Exception:
            self.close()
            raise

    def _sync(self, controls, observation):
        for instrument, data in zip((self.grasper, self.scissors), controls):
            instrument.base[:] = data.base
            for index, joint in enumerate(instrument.joints):
                joint.angle_deg = float(np.clip(data.angles_deg[index], joint.config.lower_deg, joint.config.upper_deg))
                joint.target_deg = float(np.clip(data.targets_deg[index], joint.config.lower_deg, joint.config.upper_deg))
                joint.velocity_deg_s = float(data.velocities_deg_s[index])
        self.grasper.observe(observation.hinge, observation.jaw_gap)
        self.scissors.observe(observation.scissors.hinge, observation.scissors.gap)

    @property
    def input_context(self):
        if self.native.closed:
            raise RuntimeError('HYC tissue session is closed')
        return self.driver.input_context

    def submit(self, payload):
        return input_motion(self, payload)

    def step(self, payload=None, *, stage='external', include_surface=True):
        if self.native.closed:
            raise RuntimeError('HYC tissue session is closed')
        # Input updates base/targets once. Device HYC owns ALL joint advance calls.
        context = self.input_context
        pending, motion = context.snapshot(), self.driver.capture_motion()
        self.native.frame_started = False
        try:
            self.driver.apply_inputs(payload, dt_s=self.settings.dt, consume=False)
            commands = instrument_commands((self.grasper, self.scissors))
            observation, controls, substeps = self.native.step_hyc(commands)
            self._sync(controls, observation)
            step_count = self.step_count + 1
            frame = CoupledFrame(step_count, step_count * self.settings.dt, stage, substeps,
                                 controls, observation, self.native.surface() if include_surface else None)
            context.consume()
        except Exception:
            if self.native.frame_started or self.native.closed:
                self.close()
            else:
                self.driver.restore_motion(motion)
                context.restore(pending)
            raise
        self.step_count, self.frame = step_count, frame
        return self.frame

    def endpoint_payload(self, command):
        """Use the teacher's endpoint demonstrations as external HYC base/opening targets."""
        sections = []
        for instrument, hinge, axes, gap in (
            (self.grasper, command.hinge, (self.settings.jaw_axis, self.settings.jaw_normal),
             self.config.grasper.max_gap_cm * (1-command.closure)),
            (self.scissors, command.blade_center,
             scissors_frame(command.scissors_pitch_deg, command.scissors_roll_deg, command.scissors_yaw_deg),
             self.config.scissors.max_gap_cm * (1-command.scissors_closure)),
        ):
            axis, normal = np.array(axes[0]), np.array(axes[1])
            endpoint = np.eye(4)
            endpoint[:3, :3] = np.column_stack((axis, normal, np.cross(axis, normal)))
            endpoint[:3, 3] = hinge
            local = instrument.roll.local_transform() @ instrument.pitch.local_transform() @ instrument.yaw.local_transform()
            base = endpoint @ np.linalg.inv(local)
            opening = np.degrees(2*np.arcsin(np.clip(gap/(2*instrument.config.jaw_length_cm), 0, .95)))
            opening = float(np.clip(opening, instrument.opening.config.lower_deg, instrument.opening.config.upper_deg))
            sections.append({'base_position_cm': base[:3, 3].tolist(),
                             'base_quaternion_xyzw': Rotation.from_matrix(base[:3, :3]).as_quat().tolist(),
                             'opening_deg': opening})
        return {'grasper': sections[0], 'scissors': sections[1], 'is_cutting': command.scissors_cutting}

    def run_stages(self, stages=None, *, step_limit=None, include_surface=True,
                   initial_command=None, hold_grasper=False):
        stages = self.scene.stages if stages is None else stages
        previous = stages[0].command if initial_command is None else initial_command
        for stage in stages:
            previous = stage_start(stage.name, previous, self.frame.observation)
            for index in range(stage.steps):
                if step_limit is not None and self.step_count >= step_limit:
                    return
                target = interpolate(previous, stage.command, (index+1)/(stage.steps*stage.ramp))
                payload = self.endpoint_payload(target)
                if hold_grasper:
                    # Keep the acquired grasp's base and wrist targets while the scissors follow the sequence
                    payload['grasper'] = {'opening_deg': self.grasper.opening.target_deg}
                yield self.step(payload, stage=stage.name, include_surface=include_surface)
            previous = stage.command

    def surface(self):
        return self.native.surface()

    def reset(self):
        self.close()
        self._open()
        return self.frame

    def close(self):
        if hasattr(self, 'driver'):
            self.driver.close()
        if self.native is not None:
            self.native.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close()
