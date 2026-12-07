"""Apply caller-supplied commands using the existing motion or coupled physics implementation."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from HYC.senario_control.external_io import load_sequence
from HYC.senario_control.external_io.motion_input import finite_number
from HYC.senario_control.instrument_control.instruments import Grasper, Scissors
from HYC.senario_control.instrument_driver import MotionBridge, input_motion
from HYC.senario_control.parameters.instruments import load_config
from HYC.HYCtissue.coupling import CoupledSession


@dataclass(frozen=True)
class PythonMotionFrame:
    step: int
    time_s: float
    stage: str
    motion: dict


class ExternalMotionDriver:
    """Own a motion session; submit stages commands and step advances one fixed timestep.

    Python mode returns PythonMotionFrame. Coupled mode returns the native CoupledFrame, including actual transforms
    and tissue feedback. File replay validates the entire sequence before advancing. No files are written by this API.
    """

    def __init__(self, *, mode="python", config: str | Path | None = None, scene=None, dt_s=None):
        if mode not in ("python", "coupled"):
            raise ValueError("mode must be python or coupled")
        if dt_s is not None:
            dt_s = finite_number(dt_s, "dt_s")
            if dt_s <= 0:
                raise ValueError("dt_s must be positive")
        self.mode = mode
        self.session = None
        self.bridge = None
        self.is_closed = False
        self._step_count = 0
        self._frame = None
        if mode == "python":
            configured = load_config(config)
            if dt_s is None:
                assert configured.external_scene is not None
                dt_s = configured.external_scene.dt_s
            self._dt_s = dt_s
            self.bridge = MotionBridge(Grasper(configured.grasper), Scissors(configured.scissors))
            self._frame = PythonMotionFrame(0, 0.0, "initial", self.bridge.snapshot())
        else:
            self.session = CoupledSession(scene, config=config)
            if dt_s is not None and not np.isclose(dt_s, self.session.settings.dt, rtol=1e-6, atol=0):
                self.session.close()
                self.is_closed = True
                raise ValueError("Coupled dt_s must match the configured tissue timestep")
            self._dt_s = self.session.settings.dt

    @property
    def dt_s(self):
        return self._dt_s

    @property
    def frame(self):
        return self._frame if self.session is None else self.session.frame

    @property
    def grasper(self):
        return self.bridge.grasper if self.session is None else self.session.grasper

    @property
    def scissors(self):
        return self.bridge.scissors if self.session is None else self.session.scissors

    def _require_open(self):
        if self.is_closed:
            raise RuntimeError("External motion driver is closed")

    @property
    def input_context(self):
        self._require_open()
        return self.bridge.input_context if self.session is None else self.session.input_context

    def submit(self, payload):
        """Validate and stage an input mapping without advancing the simulation."""
        self._require_open()
        return input_motion(self, payload)

    def step(self, payload=None, *, stage="external", include_surface=True):
        self._require_open()
        if self.session is not None:
            return self.session.step(payload, stage=stage, include_surface=include_surface)
        motion = self.bridge.step(payload, dt_s=self.dt_s)
        self._step_count += 1
        self._frame = PythonMotionFrame(self._step_count, self._step_count * self.dt_s, stage, motion)
        return self._frame

    def replay(self, path):
        """Yield one frame per sequence step; sequence dt_s must match this driver."""
        self._require_open()
        sequence = load_sequence(path, configs=self.input_context.configs)
        if not np.isclose(sequence["dt_s"], self.dt_s, rtol=1e-6, atol=0):
            raise ValueError("Input dt_s must match driver.dt_s; resample the input first")
        if not sequence["stages"]:
            raise ValueError("External motion replay needs at least one stage")
        for stage in sequence["stages"]:
            input_motion(self, stage["input"])
            for _ in range(stage["steps"]):
                yield self.step(stage=stage["name"])

    def close(self):
        if not self.is_closed:
            if self.session is not None:
                self.session.close()
            else:
                self.bridge.close()
            self.is_closed = True

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.close()
