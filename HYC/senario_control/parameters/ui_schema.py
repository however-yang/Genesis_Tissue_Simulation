"""Descriptions for supported appearance controls; values come from render.toml."""

from HYC.senario_control.parameters.render import LIGHT_GAIN_MAX, LIGHT_GAIN_MIN, RenderSettings


def rendering_fields(settings: RenderSettings):
    return ({
        "key": "lighting.gain", "group": "lighting", "kind": "float",
        "label_zh": "灯光倍率", "label_en": "Light gain", "unit": "x",
        "default": settings.light_gain, "minimum": LIGHT_GAIN_MIN, "maximum": LIGHT_GAIN_MAX,
        "application": "frame_boundary",
        "description_zh": "按冻结的老师灯光基线计算，在完成上一帧后应用。",
        "description_en": "Scale the frozen teacher light baseline after the previous frame completes.",
    },)
