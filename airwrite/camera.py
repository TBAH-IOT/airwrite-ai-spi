from __future__ import annotations

import threading
import time


class LatestCamera:
    """One-slot capture buffer. Main loop can detect a stalled capture thread."""

    def __init__(self, source, mirror=False):
        import cv2
        self.cv2, self.mirror = cv2, mirror
        source = int(source) if str(source).isdigit() else source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError("Camera/RTSP source could not be opened")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.latest = None
        self.running = True
        self.thread = threading.Thread(target=self._capture, daemon=True)
        self.thread.start()

    def _capture(self):
        frame_id = 0
        try:
            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    break
                if self.mirror:
                    frame = self.cv2.flip(frame, 1)
                frame_id += 1
                packet = frame_id, time.monotonic(), frame
                with self.lock:
                    self.latest = packet
        finally:
            self.cap.release()
            self.running = False

    def read(self, after_id):
        with self.lock:
            return self.latest if self.latest is not None and self.latest[0] > after_id else None

    def close(self):
        self.running = False
        self.thread.join(timeout=1)
