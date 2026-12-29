"""Runs the robot in real time and keeps the latest picture of it, for scripts/watch.py."""

import io
import math
import threading
import time

from PIL import Image

from supermimic_g1.robot import DT
from supermimic_g1.robot_view import RobotView

STEPS_PER_PICTURE = 2  # 25 pictures a second


class LiveShow:
    def __init__(self, view: RobotView):
        self.view, self.falls, self.overlay = view, 0, False
        self.push, self.jump = (0.0, 0.0), None
        self.picture, self.ready = b"", threading.Condition()

    def run(self) -> None:
        due = time.perf_counter()
        while True:
            if self.jump is not None:
                self.view.jump_to(self.jump)
                self.jump, self.falls = None, 0
            for _ in range(STEPS_PER_PICTURE):
                push, self.push = self.push, (0.0, 0.0)
                self.falls += self.view.step(push)
            picture = io.BytesIO()
            Image.fromarray(self.view.picture(self.overlay)).save(picture, "JPEG", quality=85)
            with self.ready:
                self.picture = picture.getvalue()
                self.ready.notify_all()
            due = max(due + STEPS_PER_PICTURE * DT, time.perf_counter() - DT)
            time.sleep(max(0.0, due - time.perf_counter()))

    def next_picture(self) -> bytes:
        with self.ready:
            self.ready.wait()
            return self.picture

    def status(self) -> dict:
        length = self.view.motion.length * DT
        return {"seconds": self.view.seconds(), "length": length, "falls": self.falls}

    def control(self, change: dict) -> None:
        if "push" in change:
            right, away = (min(1.5, max(-1.5, float(value))) for value in change["push"])
            facing = math.radians(self.view.camera.azimuth)
            cos, sin = math.cos(facing), math.sin(facing)
            self.push = (right * sin + away * cos, away * sin - right * cos)
        if "overlay" in change:
            self.overlay = bool(change["overlay"])
        if "seconds" in change:
            self.jump = float(change["seconds"])
        if "turn" in change:
            self.view.camera.azimuth += float(change["turn"])
