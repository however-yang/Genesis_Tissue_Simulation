"""外部输入样例和输出位置；参数默认值仍由 parameters/config.toml 管理。"""
from pathlib import Path
from HYC.paths import TEST_SCENARIO_ROOT, resolve_hyc_path

IO_ROOT = Path(__file__).resolve().parent
INPUT_ROOT = TEST_SCENARIO_ROOT
OUTPUT_ROOT = IO_ROOT / "outputs"
MOTION_SAMPLE_INPUT_PATH = INPUT_ROOT / "sample_inputs.json"
EXTERNAL_SCENE_INPUT_PATH = INPUT_ROOT / "external_scene_inputs.json"
MOTION_OUTPUT_PATH = OUTPUT_ROOT / "sample_motion.json"
EXTERNAL_SCENE_OUTPUT_PATH = OUTPUT_ROOT / "external_motion.json"
_OLD_TEST_ROOT = IO_ROOT.parent / "HYC_TEST"
_LEGACY_INPUTS = {
    _OLD_TEST_ROOT / "sample_inputs.json": MOTION_SAMPLE_INPUT_PATH,
    _OLD_TEST_ROOT / "external_scene_inputs.json": EXTERNAL_SCENE_INPUT_PATH,
}


def resolve_input_path(path):
    """兼容两个旧输入路径；用户指定的其他文件按实际路径读取。"""
    selected = resolve_hyc_path(path)
    return _LEGACY_INPUTS.get(selected, selected)
