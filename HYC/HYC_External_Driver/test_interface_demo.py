"""Explicit API calls and demo-window selection for the interface runner."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import unittest
from unittest.mock import Mock, patch

from HYC.HYC_External_Driver import ExternalMotionDriver, input_motion
from HYC.test_scenarios.interface_demo import interface_frames, main


class InterfaceDemoTests(unittest.TestCase):
    def test_frames_call_input_api_and_step_without_replay_or_submit(self):
        sequence = {"dt_s": .01, "stages": [
            {"name": "pitch", "steps": 2, "input": {"grasper": {"pitch_deg": 10}}},
            {"name": "yaw", "steps": 1, "input": {"grasper": {"yaw_deg": 5}}},
        ]}
        with ExternalMotionDriver(mode="python", dt_s=.01) as driver:
            with patch.object(driver, "replay", side_effect=AssertionError("Used replay")), \
                    patch.object(driver, "submit", side_effect=AssertionError("Used submit")), \
                    patch("HYC.test_scenarios.interface_demo.input_motion", wraps=input_motion) as ingress, \
                    patch.object(driver, "step", wraps=driver.step) as advance, redirect_stdout(StringIO()):
                frames = list(interface_frames(driver, sequence))
            self.assertEqual(ingress.call_count, 2)
            self.assertEqual(advance.call_count, 3)
            self.assertEqual([frame.step for frame in frames], [1, 2, 3])
            self.assertEqual(driver.grasper.pitch.target_deg, 10)
            self.assertEqual(driver.grasper.yaw.target_deg, 5)

    def test_bad_later_stage_fails_before_any_submission(self):
        sequence = {"dt_s": .01, "stages": [
            {"name": "good", "steps": 1, "input": {"grasper": {"pitch_deg": 10}}},
            {"name": "bad", "steps": 1, "input": {"grasper": {"pitch_deg": 1000}}},
        ]}
        with ExternalMotionDriver(mode="python", dt_s=.01) as driver:
            with self.assertRaises(ValueError):
                next(interface_frames(driver, sequence))
            self.assertEqual(driver.frame.step, 0)
            self.assertEqual(driver.input_context.pending_snapshot["grasper"], {})

    def test_python_headless_does_not_create_viewer(self):
        with patch("HYC.test_scenarios.interface_demo.MotionViewer", side_effect=AssertionError("Opened viewer")), \
                redirect_stdout(StringIO()):
            self.assertEqual(main(["--case", "smoke", "--mode", "python", "--headless"]), 0)

    def test_coupled_default_creates_and_closes_viewer(self):
        # Run the display selection against a lightweight real Python driver;
        # native stepping is covered separately by the GPU smoke run.
        def make_driver(**kwargs):
            driver = ExternalMotionDriver(mode="python", dt_s=1 / 30)
            driver.mode = "coupled"
            return driver
        viewer = Mock()
        def play(frames, **kwargs):
            # The window must receive an unconsumed generator at step zero.
            self.assertEqual(create.call_args.args[0].frame.step, 0)
            self.assertFalse(kwargs["autoplay"])
            list(frames)
            return True
        viewer.play.side_effect = play
        viewer.is_open.return_value = True
        with patch("HYC.test_scenarios.interface_demo.ExternalMotionDriver", side_effect=make_driver), \
                patch("HYC.test_scenarios.interface_demo.MotionViewer", return_value=viewer) as create, \
                redirect_stdout(StringIO()):
            self.assertEqual(main(["--case", "smoke"]), 0)
        self.assertEqual(create.call_count, 1)
        viewer.play.assert_called_once()
        viewer.hold.assert_called_once_with(playback_state="FINISHED")
        viewer.close.assert_called_once()

    def test_bad_coupled_timestep_is_rejected_before_window_creation(self):
        def make_driver(**kwargs):
            driver = ExternalMotionDriver(mode="python", dt_s=1 / 30)
            driver.mode = "coupled"
            return driver
        with patch("HYC.test_scenarios.interface_demo.ExternalMotionDriver", side_effect=make_driver), \
                patch("HYC.test_scenarios.interface_demo.MotionViewer") as create, \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(main(["--case", "sample"]), 1)
        create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
