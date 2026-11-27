import csv
import hashlib
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

from HYC.paths import HYC_ROOT, WORKSPACE_ROOT
from HYC.senario_control.external_io import load_sequence
from HYC.senario_control.parameters import HYC_CONFIG_PATH
from HYC.senario_control.parameters.paths import resolve_config_path


class LayoutTests(unittest.TestCase):
    def test_new_imports_use_only_local_teacher_copies(self):
        code = '''
import sys
from pathlib import Path
from HYC.HYC_External_Driver import ExternalMotionDriver
from HYC.HYCtissue import coupling
from HYC.teacher_dependencies.endoscopic_tissue import native_backend
assert coupling.NativeTissue is native_backend.NativeTissue
assert not any(name == 'endoscopic_tissue' or name.startswith('endoscopic_tissue.') for name in sys.modules)
with ExternalMotionDriver(mode='python') as driver:
    assert driver.step().step == 1
for name, module in list(sys.modules.items()):
    if name.startswith('HYC.') and getattr(module, '__file__', None):
        assert Path(module.__file__).resolve().is_relative_to(Path('HYC').resolve()), (name, module.__file__)
'''
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=WORKSPACE_ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_teacher_copies_match_recorded_original_content(self):
        with (HYC_ROOT / 'migration_manifest.csv').open(encoding='utf-8-sig') as source:
            dependencies = [row for row in csv.DictReader(source) if row['category'] == 'teacher_dependency']
        self.assertGreater(len(dependencies), 30)
        for row in dependencies:
            path = WORKSPACE_ROOT / row['destination']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row['source_sha256'], row['destination'])

    def test_cuda_local_include_paths_are_complete(self):
        roots = [HYC_ROOT / 'native', HYC_ROOT / 'teacher_dependencies/native',
                 HYC_ROOT / 'senario_control/parameters/cuda',
                 HYC_ROOT / 'senario_control/HYC_TEST/cuda_movecontrol',
                 HYC_ROOT / 'HYCtissue/native/vendor', HYC_ROOT / 'HYCtissue/senario_control']
        for root in roots:
            for source in root.rglob('*'):
                if source.suffix not in ('.cu', '.cuh', '.cpp', '.h'):
                    continue
                for name in re.findall(r'#\s*include\s*"([^"]+)"', source.read_text(encoding='utf-8-sig')):
                    path = (source.parent / name).resolve()
                    if not path.is_file():
                        # HYCtissue CMake explicitly adds vendor/cuda as an include directory.
                        path = (HYC_ROOT / 'HYCtissue/native/vendor/cuda' / name).resolve()
                    self.assertTrue(path.is_file(), f'{source}: {name}')
                    self.assertTrue(path.is_relative_to(HYC_ROOT), str(path))

    def test_old_input_and_config_paths_resolve_inside_hyc(self):
        original = WORKSPACE_ROOT / 'endoscopic_tissue/senario_control'
        self.assertEqual(resolve_config_path(original / 'parameters/config.toml'), HYC_CONFIG_PATH)
        self.assertEqual(resolve_config_path(original / 'configs/kidney.toml'), HYC_CONFIG_PATH)
        self.assertEqual(load_sequence(original / 'HYC_TEST/sample_inputs.json'), load_sequence())

    def test_old_imports_forward_to_the_same_implementations(self):
        pairs = [('HYCtissue.coupling', 'HYC.HYCtissue.coupling'),
                 ('HYC_External_Driver.driver', 'HYC.HYC_External_Driver.driver'),
                 ('endoscopic_tissue.senario_control.parameters', 'HYC.senario_control.parameters'),
                 ('endoscopic_tissue.senario_control.instrument_control.instruments',
                  'HYC.senario_control.instrument_control.instruments')]
        for old, new in pairs:
            self.assertIs(importlib.import_module(old), importlib.import_module(new), old)


if __name__ == '__main__':
    unittest.main()
