"""Pure appearance settings for the first teacher rendering connection."""

from dataclasses import dataclass
import math
from pathlib import Path
import tomllib


RENDER_CONFIG_PATH = Path(__file__).with_name("render.toml")
LIGHT_GAIN_MIN = 0.25
LIGHT_GAIN_MAX = 4.0


@dataclass(frozen=True)
class RenderSettings:
    light_gain: float

    def __post_init__(self):
        value = self.light_gain
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("lighting.gain must be numeric")
        if not math.isfinite(value) or not LIGHT_GAIN_MIN <= value <= LIGHT_GAIN_MAX:
            raise ValueError(f"lighting.gain must be between {LIGHT_GAIN_MIN} and {LIGHT_GAIN_MAX}")

    def snapshot(self):
        return {"lighting.gain": float(self.light_gain)}

    @classmethod
    def from_snapshot(cls, values):
        if not isinstance(values, dict) or values.keys() != {"lighting.gain"}:
            raise ValueError("Only lighting.gain is supported by this rendering connection")
        return cls(values["lighting.gain"])

    @classmethod
    def load(cls, path=RENDER_CONFIG_PATH):
        document = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        if document.keys() != {"schema_version", "backend", "lighting"}:
            raise ValueError("Invalid rendering config fields")
        if type(document["schema_version"]) is not int or document["schema_version"] != 1:
            raise ValueError("Unsupported rendering config schema")
        if document["backend"] != "teacher-pyrender" or document["lighting"].keys() != {"gain"}:
            raise ValueError("Unsupported rendering backend or lighting fields")
        return cls(document["lighting"]["gain"])
