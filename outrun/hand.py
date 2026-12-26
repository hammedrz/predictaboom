"""Steer with your index finger. The camera and the hand tracker run in their own process.

Camera pictures are used on the spot to find your hand. They are never saved or sent anywhere.
"""
import math
import multiprocessing as mp
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import world as w
from .speed import full_speed

MODEL = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
             "float16/1/hand_landmarker.task")
INDEX_TIP = 8  # MediaPipe's number for the tip of the index finger
CAM_W, CAM_H = 640, 480
# The part of the picture that maps to the whole arena: left, top, right, bottom. It stays away
# from the edges, above all the bottom, because the tracker needs to see your whole hand.
BOX = (0.2, 0.12, 0.8, 0.68)
PREVIEW_W, PREVIEW_H = 480, 360
LOST_AFTER = 0.3  # seconds without a hand
STARTING, READY, FAILED = 0, 1, 2


def to_arena(u, v):
    """Position in the mirrored picture (0-1) -> position in the arena."""
    return w.clamp((u - BOX[0]) / (BOX[2] - BOX[0]) * w.W, (v - BOX[1]) / (BOX[3] - BOX[1]) * w.H)


class Smoother:
    """One Euro filter: steady when the finger is still, quick when it moves fast."""

    def __init__(self, min_cutoff=1.5, beta=0.02):
        self.min_cutoff, self.beta = min_cutoff, beta
        self.t = None

    def __call__(self, t, x, y):
        p = np.array([x, y], float)
        if self.t is None or t - self.t > LOST_AFTER:
            self.p, self.v = p, np.zeros(2)
        elif t > self.t:
            dt = t - self.t
            self.v += self._alpha(1.0, dt) * ((p - self.p) / dt - self.v)
            self.p = self.p + self._alpha(self.min_cutoff + self.beta * math.hypot(*self.v), dt) * (p - self.p)
        self.t = t
        return float(self.p[0]), float(self.p[1])

    @staticmethod
    def _alpha(cutoff, dt):
        return 1 / (1 + 1 / (2 * math.pi * cutoff * dt))


# ---- cameras ----

class OpenCVCamera:
    mirrored = False

    def __init__(self, index):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # we want the newest picture, not every picture

    def read(self):
        ok, frame = self.cap.read()
        return self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB) if ok else None

    def close(self):
        self.cap.release()


class LibcameraCamera:
    """For tablets like the Surface, whose cameras OpenCV cannot read."""

    mirrored = True  # the Surface front camera already gives a mirror picture

    def __init__(self, name):
        name = name.replace("\\", "\\\\")
        self.p = subprocess.Popen(
            ["gst-launch-1.0", "-q", "libcamerasrc", f'camera-name="{name}"', "!",
             "queue", "leaky=downstream", "max-size-buffers=1", "!", "videoconvert", "!", "videoscale", "!",
             f"video/x-raw,format=RGB,width={CAM_W},height={CAM_H}", "!", "fdsink", "fd=1", "sync=false"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def read(self):
        size = CAM_W * CAM_H * 3
        data = self.p.stdout.read(size)
        return np.frombuffer(data, np.uint8).reshape(CAM_H, CAM_W, 3) if len(data) == size else None

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(2)
        except subprocess.TimeoutExpired:
            self.p.kill()


class Newest:
    """Reads a camera in a thread and hands out only the newest picture, so old ones never queue up."""

    def __init__(self, camera):
        self.camera, self.frame, self.done = camera, None, False
        self.mirrored = camera.mirrored
        self.ready = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.done:
            frame = self.camera.read()
            with self.ready:
                self.frame = frame
                self.done = self.done or frame is None
                self.ready.notify()

    def read(self, timeout=10):
        with self.ready:
            self.ready.wait_for(lambda: self.frame is not None or self.done, timeout)
            frame, self.frame = self.frame, None
            return frame

    def close(self):
        self.done = True
        self.thread.join(1)  # let it finish the picture it is reading
        self.camera.close()


def libcamera_front():
    """The name of a built-in front camera that needs libcamera, or None."""
    if not (sys.platform == "linux" and shutil.which("cam") and shutil.which("gst-launch-1.0")):
        return None
    try:
        out = subprocess.run(["cam", "-l"], capture_output=True, text=True, timeout=10).stdout
    except (subprocess.TimeoutExpired, OSError):
        return None
    found = re.search(r"^\d+: Internal front camera \((.+)\)$", out, re.M)
    return found[1] if found else None


def open_camera(index):
    front = libcamera_front() if index is None else None
    return Newest(LibcameraCamera(front) if front else OpenCVCamera(index or 0))


# ---- the tracking process ----

def ensure_model():
    if not MODEL.exists():
        MODEL.parent.mkdir(exist_ok=True)
        part = MODEL.with_suffix(".download")
        urllib.request.urlretrieve(MODEL_URL, part)
        part.replace(MODEL)


def make_tracker():
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    # Passing the bytes avoids MediaPipe's trouble with some Windows paths.
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=1))


def find_fingertip(tracker, rgb, ms):
    """(u, v) of the index fingertip in the picture, 0-1, or None."""
    import mediapipe
    hands = tracker.detect_for_video(
        mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=rgb), ms).hand_landmarks
    return (hands[0][INDEX_TIP].x, hands[0][INDEX_TIP].y) if hands else None


def _run(state, preview, errors, camera_index):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    full_speed()
    camera = tracker = None
    try:
        ensure_model()
        tracker = make_tracker()
        camera = open_camera(camera_index)
        smooth, start, last, ms, fps = Smoother(), time.time(), -1, 0.0, 0.0
        before = None
        while not state[8] and mp.parent_process().is_alive():
            frame = camera.read()
            if frame is None:
                raise RuntimeError("the camera gives no picture. Is another program using it?")
            now = time.time()
            if camera.mirrored == bool(state[9]):  # your right should be the screen's right
                frame = np.ascontiguousarray(frame[:, ::-1])
            stamp = max(last + 1, int((now - start) * 1000))  # must always increase
            tip = find_fingertip(tracker, frame, stamp)
            last = stamp
            ms += 0.1 * ((time.time() - now) * 1000 - ms)
            if before:
                fps += 0.1 * (1 / max(now - before, 1e-3) - fps)
            before = now
            rows = np.arange(PREVIEW_H) * frame.shape[0] // PREVIEW_H
            cols = np.arange(PREVIEW_W) * frame.shape[1] // PREVIEW_W
            preview.raw = frame[rows[:, None], cols].tobytes()
            with state.get_lock():
                if tip:
                    state[1:3] = smooth(now, *to_arena(*tip))
                    state[3] = now
                    state[6:8] = tip
                state[4], state[5] = fps, ms
                state[0] = READY
    except Exception as e:
        errors.put(f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e))
        state[0] = FAILED
    finally:
        if camera:
            camera.close()
        if tracker:
            tracker.close()
            del tracker  # while Python is still fully up, or MediaPipe complains on exit


class HandInput:
    def __init__(self, camera_index=None):
        ctx = mp.get_context("spawn")
        # status, x, y, time last seen, camera fps, tracking ms, fingertip u, v, please stop, flip
        self.state = ctx.Array("d", 10)
        self.preview = ctx.RawArray("c", PREVIEW_W * PREVIEW_H * 3)
        self.errors = ctx.Queue()
        self.message = None
        self.process = ctx.Process(target=_run, args=(self.state, self.preview, self.errors, camera_index),
                                   daemon=True)
        self.process.start()

    @property
    def status(self):
        return int(self.state[0]) if self.process.is_alive() else FAILED

    @property
    def error(self):
        if self.message is None:
            try:
                self.message = self.errors.get(timeout=0.5)
            except Exception:
                self.message = "the camera process stopped unexpectedly"
        return self.message

    @property
    def visible(self):
        return self.status == READY and time.time() - self.state[3] < LOST_AFTER

    @property
    def point(self):
        with self.state.get_lock():
            return self.state[1], self.state[2]

    @property
    def fingertip(self):
        return self.state[6], self.state[7]

    @property
    def speed(self):
        return self.state[4], self.state[5]

    def flip(self):
        """Swap left and right, for cameras whose picture comes out the wrong way round."""
        self.state[9] = not self.state[9]

    def close(self):
        self.state[8] = 1
        self.process.join(4)  # some cameras need a second or two to switch off
        if self.process.is_alive():
            self.process.kill()
            self.process.join(1)
