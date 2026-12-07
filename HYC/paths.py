"""HYC relocation paths; keep explicitly known old HYC paths usable."""
from pathlib import Path

HYC_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = HYC_ROOT.parent
_MOVED_DIRECTORIES = {
    WORKSPACE_ROOT / 'endoscopic_tissue/senario_control': HYC_ROOT / 'senario_control',
    WORKSPACE_ROOT / 'HYCtissue': HYC_ROOT / 'HYCtissue',
    WORKSPACE_ROOT / 'HYC_External_Driver': HYC_ROOT / 'HYC_External_Driver',
    WORKSPACE_ROOT / 'HYC_Genesis_TEST': HYC_ROOT / 'HYC_Genesis_TEST',
    WORKSPACE_ROOT / 'HYC_Kidney_TEST': HYC_ROOT / 'HYC_Kidney_TEST',
    WORKSPACE_ROOT / 'flowcharts': HYC_ROOT / 'flowcharts',
    WORKSPACE_ROOT / 'isolated_tests/hyc-cuda-20261124': HYC_ROOT / 'verification/history/hyc-cuda-20261124',
    WORKSPACE_ROOT / 'isolated_tests/hyc-external-io-20261125': HYC_ROOT / 'verification/history/hyc-external-io-20261125',
    WORKSPACE_ROOT / 'isolated_tests/hyc-parameters-20261124': HYC_ROOT / 'verification/history/hyc-parameters-20261124',
    WORKSPACE_ROOT / 'isolated_tests/hyc-unified-config-20261125': HYC_ROOT / 'verification/history/hyc-unified-config-20261125',
}


def resolve_hyc_path(path):
    """Redirect paths under moved HYC directories; unrelated user paths retain their location."""
    selected = Path(path).expanduser().resolve()
    for old, new in _MOVED_DIRECTORIES.items():
        if selected.is_relative_to(old):
            return new / selected.relative_to(old)
    return selected
