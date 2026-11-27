"""Check the external API against real native substeps and in-memory Genesis rendering."""
import unittest
from unittest.mock import patch

import numpy as np

from HYC.teacher_dependencies.endoscopic_tissue.native_backend import NativeTissue
from HYC.senario_control.instrument_control.instruments import ArticulatedInstrument
from HYC.HYCtissue.coupled_view import CoupledView

from HYC.HYC_External_Driver.driver import ExternalMotionDriver


class CoupledExternalDriverTests(unittest.TestCase):
    def test_native_owns_advance_and_feedback_still_renders(self):
        with patch.object(ArticulatedInstrument, "advance", side_effect=AssertionError("Python advanced joints")):
            with ExternalMotionDriver(mode="coupled", scene="wall-traction") as driver:
                initial = driver.frame
                driver.submit({"grasper": {"pitch_deg": 10}, "is_cutting": False})
                self.assertEqual(driver.frame.step, 0)
                self.assertEqual(driver.frame.native_substeps, initial.native_substeps)
                frame = driver.step()
                self.assertEqual(frame.step, 1)
                self.assertEqual(frame.native_substeps - initial.native_substeps, driver.session.settings.substeps)
                self.assertAlmostEqual(frame.controls[0].targets_deg[1], 10)
                self.assertGreater(frame.controls[0].angles_deg[1], initial.controls[0].angles_deg[1])
                np.testing.assert_allclose(frame.controls[0].actual[3, :3, 3],
                                           frame.controls[0].actual_hinge_cm, atol=2e-6, rtol=0)
                view = CoupledView(driver.session.settings, driver.session.config, scene=driver.session.scene)
                try:
                    view.update_frame(frame)
                    image, _ = view.render()
                    self.assertEqual(image.shape, (720, 960, 3))
                    self.assertGreater(np.ptp(image), 0)
                finally:
                    view.close()
        self.assertFalse(NativeTissue.active_session)


if __name__ == "__main__":
    unittest.main()
