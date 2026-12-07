"""Shared data only: no GUI, physics, CUDA or OpenGL imports."""

from dataclasses import dataclass
from typing import Any

from HYC.senario_control.parameters.render import RenderSettings


@dataclass(frozen=True)
class RenderRequest:
    request_id: int
    settings: RenderSettings


@dataclass(frozen=True)
class RenderResult:
    request_id: int
    status: str
    revision: int
    settings: RenderSettings
    error: str = ""


@dataclass(frozen=True)
class RenderState:
    backend: str
    revision: int
    settings: RenderSettings
    is_connected: bool


@dataclass(frozen=True)
class RenderFrame:
    frame_id: int
    step: int
    stage: str
    timestamp: float
    revision: int
    settings: RenderSettings
    image_bgr: Any
