"""HYC relocation paths; keep explicitly known old HYC paths usable."""
from pathlib import Path

HYC_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = HYC_ROOT.parent
TEST_SCENARIO_ROOT = HYC_ROOT / 'test_scenarios'
_SCENARIO_INPUTS = {
    HYC_ROOT / 'senario_control/external_io/inputs/sample_inputs.json': TEST_SCENARIO_ROOT / 'sample_inputs.json',
    HYC_ROOT / 'senario_control/external_io/inputs/external_scene_inputs.json': TEST_SCENARIO_ROOT / 'external_scene_inputs.json',
    HYC_ROOT / 'HYC_External_Driver/example_motion.json': TEST_SCENARIO_ROOT / 'example_motion.json',
    HYC_ROOT / 'HYC_Genesis_TEST/inputs/smoke.json': TEST_SCENARIO_ROOT / 'smoke.json',
    HYC_ROOT / 'HYC_Genesis_TEST/inputs/rotation.json': TEST_SCENARIO_ROOT / 'rotation.json',
    HYC_ROOT / 'HYC_Genesis_TEST/inputs/grasped_rotation.json': TEST_SCENARIO_ROOT / 'grasped_rotation.json',
    HYC_ROOT / 'HYC_Genesis_TEST/inputs/grasped_rotation_large.json': TEST_SCENARIO_ROOT / 'grasped_rotation_large.json',
    HYC_ROOT / 'HYC_Kidney_TEST/inputs/twist.json': TEST_SCENARIO_ROOT / 'twist.json',
}
_MOVED_DIRECTORIES = {
    WORKSPACE_ROOT / 'endoscopic_tissue/senario_control': HYC_ROOT / 'senario_control',
    WORKSPACE_ROOT / 'HYCtissue': HYC_ROOT / 'HYCtissue',
    WORKSPACE_ROOT / 'HYC_External_Driver': HYC_ROOT / 'HYC_External_Driver',
    WORKSPACE_ROOT / 'HYC_Genesis_TEST': HYC_ROOT / 'HYC_Genesis_TEST',
    WORKSPACE_ROOT / 'HYC_Kidney_TEST': HYC_ROOT / 'HYC_Kidney_TEST',
    WORKSPACE_ROOT / 'flowcharts': HYC_ROOT / 'flowcharts',
    WORKSPACE_ROOT / 'isolated_tests/hyc-cuda-20261124': HYC_ROOT / 'archive/verification-history/hyc-cuda-20261124',
    WORKSPACE_ROOT / 'isolated_tests/hyc-external-io-20261125': HYC_ROOT / 'archive/verification-history/hyc-external-io-20261125',
    WORKSPACE_ROOT / 'isolated_tests/hyc-parameters-20261124': HYC_ROOT / 'archive/verification-history/hyc-parameters-20261124',
    WORKSPACE_ROOT / 'isolated_tests/hyc-unified-config-20261125': HYC_ROOT / 'archive/verification-history/hyc-unified-config-20261125',
}
_ARCHIVED_DIRECTORIES = {
    HYC_ROOT / 'verification/history': HYC_ROOT / 'archive/verification-history',
    HYC_ROOT / 'verification/standalone-build': HYC_ROOT / 'archive/verification-20261127/standalone-build',
    HYC_ROOT / 'verification/genesis-smoke': HYC_ROOT / 'archive/verification-20261127/genesis-smoke',
    HYC_ROOT / 'HYCtissue/results': HYC_ROOT / 'archive/test-results/HYCtissue/results',
    HYC_ROOT / 'HYC_Genesis_TEST/results': HYC_ROOT / 'archive/test-results/HYC_Genesis_TEST/results',
    HYC_ROOT / 'HYC_Kidney_TEST/results': HYC_ROOT / 'archive/test-results/HYC_Kidney_TEST/results',
    HYC_ROOT / 'senario_control/HYC_TEST/results': HYC_ROOT / 'archive/test-results/HYC_TEST/results',
    HYC_ROOT / 'flowcharts': HYC_ROOT / 'archive/flowcharts-20261124',
}
_ARCHIVED_FILES = {
    HYC_ROOT / 'verification' / name: HYC_ROOT / 'archive/verification-20261127' / name
    for name in ('summary.json', 'relocation_baseline.json', 'python_cli.jsonl',
                 'legacy_cli.jsonl', 'legacy_sample_motion.json', 'README.md')
}
_ARCHIVED_FILES.update({
    HYC_ROOT / 'HYCtissue/TEST_REPORT.md': HYC_ROOT / 'archive/test-results/HYCtissue/TEST_REPORT.md',
    HYC_ROOT / 'HYC_Genesis_TEST/TEST_REPORT.md': HYC_ROOT / 'archive/test-results/HYC_Genesis_TEST/TEST_REPORT.md',
})


def resolve_hyc_path(path):
    """Resolve moved/history inputs; new files at the original output location take precedence."""
    selected = Path(path).expanduser().resolve()
    for old, new in _MOVED_DIRECTORIES.items():
        if selected.is_relative_to(old):
            selected = new / selected.relative_to(old)
            break
    # Writers keep using their normal results paths. A new result must not be hidden by an older archive.
    if selected.exists():
        return selected
    if selected in _SCENARIO_INPUTS:
        return _SCENARIO_INPUTS[selected]
    if selected in _ARCHIVED_FILES:
        return _ARCHIVED_FILES[selected]
    for old, new in _ARCHIVED_DIRECTORIES.items():
        if selected.is_relative_to(old):
            return new / selected.relative_to(old)
    return selected
