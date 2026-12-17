"""Cheap motion gate: only frames where something changed are worth a (paid / slow) vision-model call."""
import cv2


class MotionGate:
    def __init__(self, min_area=0.01, pixel_delta=25, cooldown_s=10.0):
        self.min_area, self.pixel_delta, self.cooldown_s = min_area, pixel_delta, cooldown_s
        self.prev = None
        self.last_trigger = -1e9

    def update(self, frame, ts):
        """Return (triggered, score). score = fraction of pixels that changed."""
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        if self.prev is None:
            self.prev = gray
            return False, 0.0
        diff = cv2.absdiff(self.prev, gray)
        self.prev = gray
        score = float((diff > self.pixel_delta).mean())
        if score >= self.min_area and ts - self.last_trigger >= self.cooldown_s:
            self.last_trigger = ts
            return True, score
        return False, score