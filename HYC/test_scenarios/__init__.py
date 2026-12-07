"""Canonical JSON scenarios; names select files without starting a simulation."""
from types import MappingProxyType

from HYC.paths import TEST_SCENARIO_ROOT

SCENARIOS = MappingProxyType({
    "sample": TEST_SCENARIO_ROOT / "sample_inputs.json",
    "external-scene": TEST_SCENARIO_ROOT / "external_scene_inputs.json",
    "external-motion": TEST_SCENARIO_ROOT / "example_motion.json",
    "smoke": TEST_SCENARIO_ROOT / "smoke.json",
    "rotation": TEST_SCENARIO_ROOT / "rotation.json",
    "grasped-rotation": TEST_SCENARIO_ROOT / "grasped_rotation.json",
    "grasped-rotation-large": TEST_SCENARIO_ROOT / "grasped_rotation_large.json",
    "kidney-twist": TEST_SCENARIO_ROOT / "twist.json",
})


def scenario_path(name):
    try:
        return SCENARIOS[name]
    except KeyError as error:
        raise ValueError(f"Unknown JSON scenario: {name}") from error


__all__ = ("SCENARIOS", "scenario_path")
