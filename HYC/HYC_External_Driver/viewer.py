"""Display externally driven coupled frames without image export."""
import cv2

from HYC.HYCtissue.coupled_view import CoupledView
from HYC.HYCtissue.run import draw_frame, manual_input


class MotionViewer:
    def __init__(self, driver):
        assert driver.session is not None
        self.driver = driver
        self.window = "HYC external motion | Python driver"
        self.selected = "grasper"
        self.view = CoupledView(driver.session.settings, driver.session.config, scene=driver.session.scene)
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 960, 720)

    def draw(self, frame, *, playback=False, playback_state=None):
        cv2.imshow(self.window, draw_frame(self.view, frame, self.selected,
                                         demo=playback, playback_state=playback_state))

    def is_open(self, key):
        return key != 27 and cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) >= 1

    def show(self, frame):
        self.draw(frame, playback=True)
        key = cv2.waitKey(max(1, round(self.driver.dt_s * 1000))) & 255
        if key == 32:
            while self.is_open(key):
                key = cv2.waitKey(30) & 255
                if key == 32:
                    break
        return self.is_open(key)

    def play(self, frames, *, autoplay=False):
        """Show the current frame first; only consume frames on Space or N.

        Pass a lazy iterator (such as a generator of driver.step() calls).
        Return True on completion, False when the window is closed or Esc is pressed.
        N pauses playback and advances exactly one frame. Pausing never calls step.
        """
        frames = iter(frames)
        running = autoplay
        self.draw(self.driver.frame, playback=True,
                  playback_state="PLAYING" if running else "PAUSED")
        while True:
            key = cv2.waitKey(max(1, round(self.driver.dt_s * 1000)) if running else 30) & 255
            if not self.is_open(key):
                return False
            if key == 32:
                running = not running
                self.draw(self.driver.frame, playback=True,
                          playback_state="PLAYING" if running else "PAUSED")
            single_step = key in (ord("n"), ord("N"))
            if single_step:
                running = False
            if running or single_step:
                try:
                    frame = next(frames)
                except StopIteration:
                    self.draw(self.driver.frame, playback=True, playback_state="FINISHED")
                    return True
                self.draw(frame, playback=True,
                          playback_state="PLAYING" if running else "PAUSED")

    def hold(self, *, playback_state=None):
        self.draw(self.driver.frame, playback=True, playback_state=playback_state)
        while self.is_open(cv2.waitKey(30) & 255):
            pass

    def manual(self, steps=None):
        """Wait for keyboard input; the initial state is paused."""
        is_running = False
        while True:
            self.draw(self.driver.frame)
            raw = cv2.waitKey(max(1, round(self.driver.dt_s * 1000))) & 255
            if not self.is_open(raw):
                return
            key = chr(raw) if raw < 128 else ""
            if key in ("1", "2"):
                self.selected = "grasper" if key == "1" else "scissors"
            elif key == " ":
                is_running = not is_running
            elif key == "r":
                self.driver.session.reset()
                is_running = False
            else:
                payload = manual_input(self.driver.session, key, self.selected)
                if payload is not None:
                    self.driver.submit(payload)
            if is_running or key == "n":
                frame = self.driver.step(stage="keyboard")
                yield frame
                if steps is not None and frame.step >= steps:
                    return

    def close(self):
        cv2.destroyWindow(self.window)
        self.view.close()
