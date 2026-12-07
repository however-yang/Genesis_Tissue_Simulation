"""Playback must not advance the public driver until the user starts or steps."""
import unittest
from unittest.mock import Mock, patch

from HYC.HYC_External_Driver import ExternalMotionDriver, input_motion
from HYC.HYC_External_Driver.viewer import MotionViewer


class MotionViewerPlaybackTests(unittest.TestCase):
    def play_keys(self, driver, frames, events, *, autoplay=False):
        viewer = MotionViewer.__new__(MotionViewer)
        viewer.driver = driver
        viewer.window = "test"
        drawn = []
        viewer.draw = Mock(side_effect=lambda frame, **kwargs:
                           drawn.append((frame.step, kwargs["playback_state"])))
        events = iter(events)

        def key_event(delay):
            expected_step, key = next(events)
            self.assertEqual(driver.frame.step, expected_step,
                             "Playback consumed a frame while paused or before showing it")
            self.assertTrue(drawn)
            self.assertEqual(drawn[-1][0], expected_step)
            return key

        with patch("HYC.HYC_External_Driver.viewer.cv2.waitKey", side_effect=key_event), \
                patch("HYC.HYC_External_Driver.viewer.cv2.getWindowProperty", return_value=1):
            completed = viewer.play(frames, autoplay=autoplay)
        return completed, drawn

    def test_initial_pause_and_n_advance_exactly_one_frame(self):
        with ExternalMotionDriver(mode="python", dt_s=1 / 30) as driver:
            input_motion(driver, {"grasper": {"roll_deg": 15, "pitch_deg": 10}})
            frames = (driver.step() for _ in range(60))
            completed, drawn = self.play_keys(driver, frames, [
                (0, -1), (0, ord("n")), (1, -1), (1, ord("N")), (2, -1), (2, 27),
            ])
            self.assertFalse(completed)
            self.assertEqual(drawn, [(0, "PAUSED"), (1, "PAUSED"), (2, "PAUSED")])
            self.assertEqual(driver.frame.step, 2)
            self.assertAlmostEqual(driver.grasper.roll.angle_deg, 6)
            self.assertAlmostEqual(driver.grasper.pitch.angle_deg, 4)

    def test_space_toggles_and_n_pauses_a_running_sequence(self):
        with ExternalMotionDriver(mode="python", dt_s=1 / 30) as driver:
            frames = (driver.step() for _ in range(60))
            completed, drawn = self.play_keys(driver, frames, [
                (0, 32), (1, 32), (1, -1), (1, 32), (2, ord("n")), (3, -1), (3, 27),
            ])
            self.assertFalse(completed)
            self.assertIn((1, "PAUSED"), drawn)
            self.assertEqual(drawn[-1], (3, "PAUSED"))
            self.assertEqual(driver.frame.step, 3)

    def test_escape_at_initial_frame_does_not_submit_or_advance(self):
        with ExternalMotionDriver(mode="python", dt_s=1 / 30) as driver:
            def frames():
                input_motion(driver, {"grasper": {"roll_deg": 15}})
                yield driver.step()
            completed, drawn = self.play_keys(driver, frames(), [(0, 27)])
            self.assertFalse(completed)
            self.assertEqual(drawn, [(0, "PAUSED")])
            self.assertEqual(driver.input_context.pending_snapshot["grasper"], {})

    def test_autoplay_displays_initial_frame_and_stops_at_generator_end(self):
        with ExternalMotionDriver(mode="python", dt_s=1 / 30) as driver:
            completed, drawn = self.play_keys(driver, (driver.step() for _ in range(2)),
                                             [(0, -1), (1, -1), (2, -1)], autoplay=True)
            self.assertTrue(completed)
            self.assertEqual(drawn, [(0, "PLAYING"), (1, "PLAYING"),
                                    (2, "PLAYING"), (2, "FINISHED")])
            self.assertEqual(driver.frame.step, 2)


if __name__ == "__main__":
    unittest.main()
