"""Scenario relocation, named CLI replay and single-ingress regression checks."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

from HYC.HYC_External_Driver.cli import main
from HYC.HYC_External_Driver.driver import ExternalMotionDriver
from HYC.senario_control.external_io import load_sequence
from HYC.senario_control.instrument_driver import input_motion
from HYC.test_scenarios import SCENARIOS, scenario_path
from HYC.paths import TEST_SCENARIO_ROOT, WORKSPACE_ROOT


class NamedScenarioTests(unittest.TestCase):
    def test_all_scenarios_moved_without_byte_changes_and_old_paths_still_load(self):
        with (TEST_SCENARIO_ROOT / "relocation_manifest.csv").open(encoding="utf-8-sig") as source:
            moved = list(csv.DictReader(source))
        self.assertEqual(len(moved), 8)
        self.assertEqual(set(SCENARIOS.values()), {WORKSPACE_ROOT / row["Destination"] for row in moved})
        for row in moved:
            with self.subTest(original=row["Original"]):
                original = WORKSPACE_ROOT / row["Original"]
                destination = WORKSPACE_ROOT / row["Destination"]
                self.assertFalse(original.exists())
                self.assertEqual(hashlib.sha256(destination.read_bytes()).hexdigest().upper(), row["Sha256"])
                self.assertEqual(load_sequence(original), load_sequence(destination))

    def test_listing_never_creates_a_driver(self):
        output = StringIO()
        with patch("HYC.HYC_External_Driver.cli.ExternalMotionDriver", side_effect=AssertionError("Opened driver")), \
                redirect_stdout(output):
            code = main(["--list-cases"])
        self.assertEqual(code, 0)
        self.assertEqual(len(output.getvalue().splitlines()), 8)
        for name in SCENARIOS:
            self.assertIn(name + ":", output.getvalue())

    def test_each_named_case_replays_through_input_function_with_original_timestep(self):
        for name, path in SCENARIOS.items():
            with self.subTest(case=name):
                sequence = load_sequence(path)
                drivers = []
                def make_driver(**kwargs):
                    driver = ExternalMotionDriver(**kwargs)
                    drivers.append(driver)
                    return driver
                with patch("HYC.HYC_External_Driver.cli.ExternalMotionDriver", side_effect=make_driver), \
                        patch("HYC.HYC_External_Driver.driver.input_motion", wraps=input_motion) as ingress, \
                        redirect_stdout(StringIO()):
                    code = main(["--case", name, "--mode", "python", "--headless"])
                self.assertEqual(code, 0)
                self.assertEqual(ingress.call_count, len(sequence["stages"]))
                self.assertEqual(drivers[0].frame.step, sum(stage["steps"] for stage in sequence["stages"]))
                self.assertEqual(drivers[0].dt_s, sequence["dt_s"])
                self.assertEqual(drivers[0].frame.time_s, drivers[0].frame.step * sequence["dt_s"])
                self.assertTrue(drivers[0].is_closed)

    def test_case_output_cannot_overwrite_input_or_bypass_legacy_alias_guard(self):
        path = scenario_path("smoke")
        original_bytes = path.read_bytes()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(["--case", "smoke", "--mode", "python", "--output", str(path)])
        old = TEST_SCENARIO_ROOT.parent / "HYC_Genesis_TEST/inputs/smoke.json"
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(["--input", str(old), "--mode", "python", "--output", str(path)])
        self.assertEqual(path.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
