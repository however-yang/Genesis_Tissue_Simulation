"""Check the external API against real native substeps and in-memory Genesis rendering."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from HYC.teacher_dependencies.endoscopic_tissue.native_backend import NativeTissue
from HYC.senario_control.instrument_control.instruments import ArticulatedInstrument
from HYC.HYCtissue.coupled_view import CoupledView

from HYC.HYC_External_Driver import ExternalMotionDriver, input_motion


class CoupledExternalDriverTests(unittest.TestCase):
    def test_native_owns_advance_and_feedback_still_renders(self):
        with patch.object(ArticulatedInstrument, "advance", side_effect=AssertionError("Python advanced joints")):
            with ExternalMotionDriver(mode="coupled", scene="wall-traction") as driver:
                initial = driver.frame
                input_motion(driver, {"grasper": {"roll_deg": 15, "pitch_deg": 10}, "is_cutting": False})
                self.assertEqual(driver.frame.step, 0)
                self.assertEqual(driver.frame.native_substeps, initial.native_substeps)
                frames = {0: initial}
                for step in range(1, 61):
                    frame = driver.step(include_surface=step in (1, 2, 5, 60))
                    if step in (1, 2, 5, 60):
                        frames[step] = frame
                for step, frame in frames.items():
                    self.assertEqual(frame.step, step)
                    self.assertEqual(frame.native_substeps - initial.native_substeps,
                                     step * driver.session.settings.substeps)
                    np.testing.assert_allclose(frame.controls[0].angles_deg[:2],
                                               [min(3 * step, 15), min(2 * step, 10)], atol=2e-5, rtol=0)
                    np.testing.assert_allclose(frame.controls[0].actual[3, :3, 3],
                                               frame.controls[0].actual_hinge_cm, atol=2e-6, rtol=0)
                    np.testing.assert_allclose(frame.controls[0].actual[:4, :3, :3],
                                               frame.controls[0].commanded[:4, :3, :3], atol=2e-6, rtol=0)
                self.assertAlmostEqual(frames[1].controls[0].targets_deg[1], 10)
                self.assertGreater(np.linalg.norm(frames[1].controls[0].actual[3, :3, :3]
                                                 - initial.controls[0].actual[3, :3, :3]), .01)
                view = CoupledView(driver.session.settings, driver.session.config, scene=driver.session.scene)
                try:
                    images = {}
                    for step in (0, 1, 5):
                        # Freeze tissue and camera so differences come from the instruments,
                        # without the changing step/time text or deforming tissue.
                        view.update_frame(replace(initial, controls=frames[step].controls))
                        images[step], _ = view.render()
                        images[step] = images[step].copy()
                        self.assertEqual(images[step].shape, (720, 960, 3))
                        self.assertGreater(np.ptp(images[step]), 0)
                    changed = {step: int(np.count_nonzero(np.max(np.abs(
                        images[step].astype(np.int16) - images[0].astype(np.int16)), axis=2) > 5))
                        for step in (1, 5)}
                    for count in changed.values():
                        self.assertGreater(count, 100)
                    print("MOTION_CHECK " + json.dumps({
                        "frames": [{"step": step, "time_s": frame.time_s,
                                    "native_substeps": frame.native_substeps,
                                    "roll_pitch_deg": frame.controls[0].angles_deg[:2].tolist()}
                                   for step, frame in frames.items()],
                        "tool_render_changed_pixels_from_step_0": changed,
                    }), flush=True)
                finally:
                    view.close()
        self.assertFalse(NativeTissue.active_session)


if __name__ == "__main__":
    unittest.main()
