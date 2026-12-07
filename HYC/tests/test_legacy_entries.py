"""Verify the collected shims and fresh-process launch/import compatibility."""
import csv
import hashlib
import importlib
import os
import subprocess
import sys
import unittest

from HYC.paths import HYC_ROOT, WORKSPACE_ROOT


ENTRY_ROOT = HYC_ROOT / "legacy_entries"
ENTRY_NAMES = ("HYC_External_Driver", "HYC_Genesis_TEST", "HYC_Kidney_TEST", "HYCtissue")


class LegacyEntryTests(unittest.TestCase):
    def test_only_compatibility_files_were_collected_and_match_manifest(self):
        with (ENTRY_ROOT / "relocation_manifest.csv").open(encoding="utf-8-sig") as source:
            records = list(csv.DictReader(source))
        self.assertEqual(len(records), 12)
        self.assertEqual({row["source"].split("/")[0] for row in records}, set(ENTRY_NAMES))
        for name in ENTRY_NAMES:
            self.assertFalse((WORKSPACE_ROOT / name).exists())
            self.assertEqual({path.name for path in (ENTRY_ROOT / name).iterdir()},
                             {"__init__.py", "run.py", "README.md"})
            self.assertTrue((HYC_ROOT / name / "__init__.py").is_file())
        for row in records:
            path = WORKSPACE_ROOT / row["destination"]
            content = path.read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(), row["destination_sha256"], str(path))
            if path.name == "__init__.py":
                self.assertEqual(row["source_sha256"], row["destination_sha256"])

    def test_old_and_collected_imports_share_canonical_modules(self):
        for name in ENTRY_NAMES:
            canonical = importlib.import_module(f"HYC.{name}")
            self.assertIs(importlib.import_module(name), canonical)
            self.assertIs(importlib.import_module(f"HYC.legacy_entries.{name}"), canonical)
        self.assertIs(importlib.import_module("HYC_External_Driver.driver"),
                      importlib.import_module("HYC.HYC_External_Driver.driver"))
        self.assertIs(importlib.import_module("HYC.legacy_entries.HYCtissue.coupling"),
                      importlib.import_module("HYC.HYCtissue.coupling"))

    def test_old_first_import_works_with_explicit_search_path(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(ENTRY_ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
        result = subprocess.run([sys.executable, "-B", "-c", """
import importlib
from HYC_External_Driver import ExternalMotionDriver
from HYC.HYC_External_Driver import ExternalMotionDriver as CanonicalDriver
assert ExternalMotionDriver is CanonicalDriver
for name in ('HYC_External_Driver', 'HYC_Genesis_TEST', 'HYC_Kidney_TEST', 'HYCtissue'):
    assert importlib.import_module(name) is importlib.import_module('HYC.' + name)
with ExternalMotionDriver(mode='python') as driver:
    assert driver.step().step == 1
"""], cwd=WORKSPACE_ROOT, env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result = subprocess.run([sys.executable, "-B", "-m", "HYC_External_Driver",
                                 "--case", "smoke", "--mode", "python", "--headless"],
                                cwd=WORKSPACE_ROOT, env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Completed 3 frames", result.stdout)

    def test_relocated_launchers_bootstrap_outside_workspace_root(self):
        for name in ENTRY_NAMES:
            with self.subTest(name=name):
                result = subprocess.run([sys.executable, "-B", str(ENTRY_ROOT / name / "run.py"), "--help"],
                                        cwd=HYC_ROOT, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
