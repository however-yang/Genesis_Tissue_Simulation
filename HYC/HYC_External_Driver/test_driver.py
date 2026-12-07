"""Check external input scheduling, validation and lifecycle with the existing Python motion backend."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from HYC.senario_control.external_io import write_json

from HYC.HYC_External_Driver.driver import ExternalMotionDriver


class ExternalDriverTests(unittest.TestCase):
    def test_python_submit_step_and_persistent_velocity(self):
        with patch("HYC.HYC_External_Driver.driver.CoupledSession", side_effect=AssertionError("Opened native physics")):
            with ExternalMotionDriver(dt_s=.01) as driver:
                position = driver.grasper.base[:3, 3].copy()
                pitch = driver.grasper.pitch.angle_deg
                driver.submit({"grasper": {"linear_velocity_cm_s": [1, 0, 0], "pitch_deg": 10}})
                self.assertEqual(driver.frame.step, 0)
                np.testing.assert_array_equal(driver.grasper.base[:3, 3], position)
                frame = driver.step()
                np.testing.assert_allclose(driver.grasper.base[:3, 3], position + (.01, 0, 0), atol=1e-12, rtol=0)
                self.assertAlmostEqual(driver.grasper.pitch.angle_deg - pitch, .6)
                self.assertEqual(frame.step, 1)
                self.assertEqual(frame.time_s, .01)
                driver.step()
                np.testing.assert_allclose(driver.grasper.base[:3, 3], position + (.02, 0, 0), atol=1e-12, rtol=0)
                driver.step({"grasper": {"base_position_cm": position.tolist()}})
                driver.step()
                np.testing.assert_array_equal(driver.grasper.base[:3, 3], position)

    def test_invalid_input_preserves_pending_command_and_frame(self):
        with ExternalMotionDriver(dt_s=.01) as driver:
            driver.submit({"grasper": {"pitch_deg": 10}})
            position = driver.grasper.base.copy()
            with self.assertRaises(ValueError):
                driver.step({"scissors": {"yaw_deg": 1000}})
            with self.assertRaises(ValueError):
                driver.submit({"grasper": {"base_position_cm": [np.nan, 0, 0]}})
            self.assertEqual(driver.frame.step, 0)
            np.testing.assert_array_equal(driver.grasper.base, position)
            driver.step()
            self.assertEqual(driver.grasper.pitch.target_deg, 10)

    def test_example_replay_preserves_duration_and_final_targets(self):
        with ExternalMotionDriver(dt_s=1 / 30) as driver:
            frames = list(driver.replay(Path(__file__).parent / "example_motion.json"))
            self.assertEqual(len(frames), 120)
            self.assertEqual(frames[-1].step, 120)
            self.assertEqual(frames[-1].time_s, 4)
            self.assertEqual(frames[-1].stage, "external_return")
            np.testing.assert_allclose([joint.angle_deg for joint in driver.grasper.joints[:3]], 0, atol=1e-12)

    def test_replay_preflight_rejects_bad_later_stage_and_timestep(self):
        with TemporaryDirectory() as temporary, ExternalMotionDriver(dt_s=.01) as driver:
            path = Path(temporary) / "input.json"
            value = {"dt_s": .01, "stages": [
                {"name": "valid", "steps": 1, "input": {"grasper": {"pitch_deg": 10}}},
                {"name": "invalid", "steps": 1, "input": {"scissors": {"yaw_deg": 1000}}},
            ]}
            write_json(path, value)
            with self.assertRaises(ValueError):
                next(driver.replay(path))
            self.assertEqual(driver.frame.step, 0)
            value["stages"].pop()
            value["dt_s"] = .02
            write_json(path, value)
            with self.assertRaises(ValueError):
                next(driver.replay(path))
            self.assertEqual(driver.frame.step, 0)

    def test_context_close_and_invalid_mode_or_timestep(self):
        for value in (0, -1, np.nan, True):
            with self.assertRaises(ValueError):
                ExternalMotionDriver(dt_s=value)
        with self.assertRaises(ValueError):
            ExternalMotionDriver(mode="unknown")
        with ExternalMotionDriver() as driver:
            self.assertFalse(driver.is_closed)
        self.assertTrue(driver.is_closed)
        driver.close()
        with self.assertRaises(RuntimeError):
            driver.step()
        with self.assertRaises(RuntimeError):
            driver.submit({})


if __name__ == "__main__":
    unittest.main()
