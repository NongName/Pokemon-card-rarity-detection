"""Per-browser video state. Never call Streamlit APIs from the worker thread."""
from dataclasses import dataclass
import threading
import time

import av
import numpy as np
from streamlit_webrtc import VideoProcessorBase

from .card_detector import Detection, draw_detections


@dataclass(frozen=True)
class Snapshot:
    image: np.ndarray
    detection: Detection
    timestamp: float
    sequence: int


class CardCameraProcessor(VideoProcessorBase):
    def __init__(self, detector, clock=time.monotonic):
        self.detector = detector
        self._clock = clock
        self._lock = threading.Lock()
        self._snapshot = None
        self._generation = 0
        self._sequence = 0
        self._confidence = .35
        self._error = None
        self._count = 0
        self._milliseconds = 0.

    def set_confidence(self, value: float):
        if not np.isfinite(value) or not 0 < value < 1:
            raise ValueError("Detection confidence must be between zero and one.")
        with self._lock:
            self._confidence = float(value)

    def clear(self):
        with self._lock:
            self._snapshot = None
            self._count = 0
            self._error = None
            # A frame still in inference cannot republish a capture after Stop.
            self._generation += 1

    def on_ended(self):
        self.clear()

    def get_snapshot(self, max_age=1.5):
        with self._lock:
            item = self._snapshot
            if item is None or self._clock() - item.timestamp > max_age:
                return None
            return Snapshot(item.image.copy(), item.detection, item.timestamp, item.sequence)

    def status(self):
        with self._lock:
            return dict(error=self._error, count=self._count, milliseconds=self._milliseconds)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        started = self._clock()
        with self._lock:
            generation, confidence = self._generation, self._confidence
        try:
            detections = self.detector.detect(image, confidence)
            annotated = draw_detections(image, detections)
            with self._lock:
                if generation == self._generation:
                    self._sequence += 1
                    self._snapshot = (Snapshot(image.copy(), detections[0], started, self._sequence)
                                      if detections else None)
                    self._error = None
                    self._count = len(detections)
                    self._milliseconds = (self._clock() - started) * 1000
        except Exception as exc:
            # Fail visibly and invalidate old positives; keep the video connection alive.
            with self._lock:
                self._snapshot = None
                self._count = 0
                self._error = str(exc)
            annotated = image
        output = av.VideoFrame.from_ndarray(annotated, format="bgr24")
        output.pts = frame.pts
        if frame.time_base is not None:
            output.time_base = frame.time_base
        return output
