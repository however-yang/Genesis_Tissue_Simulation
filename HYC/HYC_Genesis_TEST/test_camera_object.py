"""Verify camera geometry, view visibility and controls on a real Genesis scene."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from HYC.HYCtissue.coupling import CoupledSession
from HYC.HYCtissue.run import draw_frame

from HYC.HYC_Genesis_TEST.rotate_then_cut import ScenarioDisplay


class CameraObjectTests(unittest.TestCase):
    def test_pose_controls_visibility_and_physics_independence(self):
        results = Path(__file__).parent / "results"
        results.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=results) as output, CoupledSession("wall-traction") as session:
            display = ScenarioDisplay(session, Path(output), True)
            try:
                marker = display.camera_object
                initial_pose = marker.camera.transform.copy()
                initial_substeps = session.frame.native_substeps
                np.testing.assert_allclose(marker.camera.pos, (.008, -.078, .048), rtol=0, atol=1e-8)
                np.testing.assert_allclose(marker.camera.lookat, (.006, -.006, .008), rtol=0, atol=1e-8)
                display.view.update_frame(session.frame)
                camera_before = marker.render_camera()
                observer_visible = marker.render_observer()
                self.assertTrue(all(node.mesh.is_visible for node in marker.nodes))
                marker.set_visible(False)
                rgb, _, _, _ = marker.observer.render(rgb=True, force_render=True)
                observer_hidden = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                changed_pixels = np.any(observer_visible != observer_hidden, axis=2).sum()
                self.assertGreater(changed_pixels, 100)
                np.testing.assert_array_equal(marker.render_camera(), camera_before)
                self.assertTrue(all(not node.mesh.is_visible for node in marker.nodes))

                marker.set_pose((.020, -.065, .055), (.012, -.004, .010))
                np.testing.assert_allclose(marker.body.matrix, marker.camera.transform, rtol=0, atol=1e-8)
                target_world = marker.target.matrix @ np.array((0, 0, -1, 1))
                np.testing.assert_allclose(target_world[:3], marker.camera.lookat, rtol=0, atol=1e-8)
                self.assertGreater(np.count_nonzero(marker.render_camera() != camera_before), 100)
                for key, offset in (("d", (.005, 0, 0)), ("a", (-.005, 0, 0)),
                                    ("w", (0, .005, 0)), ("s", (0, -.005, 0)),
                                    ("]", (0, 0, .005)), ("[", (0, 0, -.005))):
                    before = marker.camera.pos.copy()
                    display.handle_camera_key(ord(key))
                    np.testing.assert_allclose(marker.camera.pos, before + offset, rtol=0, atol=1e-8)
                    np.testing.assert_allclose(marker.body.matrix, marker.camera.transform, rtol=0, atol=1e-8)
                display.handle_camera_key(ord("v"))
                self.assertEqual(marker.mode, "camera")
                display.handle_camera_key(ord("v"))
                self.assertEqual(marker.mode, "observer")
                display.handle_camera_key(ord("r"))
                np.testing.assert_allclose(marker.camera.transform, initial_pose, rtol=0, atol=1e-7)
                np.testing.assert_array_equal(marker.render_camera(), camera_before)
                with self.assertRaises(ValueError):
                    marker.set_pose((0, 0, 0), (0, 0, 0))
                with self.assertRaises(ValueError):
                    marker.set_pose((np.nan, 0, 0), marker.camera.lookat)
                np.testing.assert_allclose(marker.camera.transform, initial_pose, rtol=0, atol=1e-7)
                display.handle_camera_key(ord("f"))
                np.testing.assert_allclose(marker.camera.transform, initial_pose, rtol=0, atol=1e-7)
                display.check_frame(session.frame)
                self.assertFalse(tuple(Path(output).rglob("*.png")))
                self.assertEqual(session.frame.native_substeps, initial_substeps)
                self.assertEqual(session.frame.step, 0)

                frame = session.step()
                display.render(frame)
                marker.set_visible(False)
                self.assertEqual(draw_frame(display.view, frame, "grasper").shape, (720, 960, 3))
                self.assertEqual(frame.native_substeps - initial_substeps, session.settings.substeps)
            finally:
                display.close()


if __name__ == "__main__":
    unittest.main()
