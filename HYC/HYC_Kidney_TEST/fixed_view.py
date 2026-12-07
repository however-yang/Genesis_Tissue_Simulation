"""Render the kidney from one fixed camera without screenshots or camera controls."""
from dataclasses import replace

import cv2
import numpy as np

from HYC.HYCtissue.coupled_view import CoupledView
from HYC.HYCtissue.run import draw_frame


class FixedKidneyDisplay:
    def __init__(self, session, output, headless):
        self.session = session
        self.output = output
        self.headless = headless
        self.window = "HYC kidney | fixed camera | grasp, twist, cut"
        self.view = CoupledView(session.settings, session.config, scene=session.scene)
        self.camera_pose = self.view.camera.transform.copy()
        self.camera_lookat = self.view.camera.lookat.copy()
        if not headless:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window, 960, 720)

    def check_camera(self):
        np.testing.assert_allclose(self.view.camera.transform, self.camera_pose, rtol=0, atol=1e-8)
        np.testing.assert_allclose(self.view.camera.lookat, self.camera_lookat, rtol=0, atol=1e-8)

    def rotation_camera(self, clearance_cm):
        self.check_camera()

    def cutting_camera(self):
        self.check_camera()

    def render(self, frame):
        self.check_camera()
        image = draw_frame(self.view, frame, "grasper", demo=True)
        observation = frame.observation
        text = (f"KIDNEY | FIXED CAMERA | grip={observation.grip_points} "
                f"| jaw load={sum(observation.jaw_load_n):.3f} N "
                f"| fractures={observation.scissors.loads.fractures}")
        cv2.putText(image, text, (12, 130), cv2.FONT_HERSHEY_SIMPLEX, .46, (235, 235, 235), 1, cv2.LINE_AA)
        return image

    def show(self, frame):
        self.check_camera()
        if self.headless:
            return True
        cv2.imshow(self.window, self.render(frame))
        key = cv2.waitKey(max(1, round(self.session.settings.dt * 1000))) & 255
        if key == 32:
            while key != 27 and cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) >= 1:
                key = cv2.waitKey(30) & 255
                if key == 32:
                    break
        return key != 27 and cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) >= 1

    def check_frame(self, frame):
        if frame.surface is None:
            frame = replace(frame, surface=self.session.surface())
        if not np.isfinite(frame.surface.vertices).all() or len(frame.surface.triangles) == 0:
            raise RuntimeError("Kidney surface must be finite and nonempty")
        image = self.render(frame)
        if image.ndim != 3 or np.ptp(image) == 0:
            raise RuntimeError("The fixed kidney camera must render visible scene variation")

    def hold(self):
        if not self.headless:
            cv2.imshow(self.window, self.render(self.session.frame))
            while cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) >= 1:
                if cv2.waitKey(30) & 255 == 27:
                    break

    def close(self):
        if not self.headless:
            cv2.destroyWindow(self.window)
        self.view.close()
