"""Local, thread-safe inference with the project's custom card-front weights."""
from dataclasses import dataclass
from pathlib import Path
import os
import threading

import cv2
import numpy as np

from .config import ROOT

MODEL_PATH = ROOT / "models" / "card_front_yolo11n.pt"


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    confidence: float


class CardDetector:
    def __init__(self, weights: Path = MODEL_PATH):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Trained card detector is missing: {weights}")
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(2)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._lock = threading.Lock()
        self._model = YOLO(str(weights))
        if self._model.names != {0: "card_front"}:
            raise ValueError("Use the custom card_front checkpoint, not a general object detector.")
        # Initialize the predictor on the UI thread, before background frames arrive.
        self.detect(np.zeros((640, 640, 3), dtype=np.uint8))

    def detect(self, bgr: np.ndarray, confidence: float = .35) -> list[Detection]:
        h, w = bgr.shape[:2]
        with self._lock:
            result = self._model.predict(bgr, conf=confidence, classes=[0], imgsz=640,
                                         max_det=5, device=self.device, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
        detections = []
        for coords, score in zip(boxes, scores):
            if not np.isfinite(coords).all() or not np.isfinite(score):
                continue
            x1, y1, x2, y2 = coords
            box = (max(0, int(np.floor(x1))), max(0, int(np.floor(y1))),
                   min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2))))
            if box[2] > box[0] and box[3] > box[1]:
                detections.append(Detection(box, float(score)))
        return sorted(detections, key=lambda d: d.confidence, reverse=True)


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    output = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        color = (53, 230, 163)
        cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), color, 3)
        cv2.putText(output, f"Card front {detection.confidence:.0%}",
                    (x1, max(22, y1 - 9)), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2,
                    cv2.LINE_AA)
    if not detections:
        cv2.putText(output, "Show the front of a card", (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (230, 230, 230), 2, cv2.LINE_AA)
    return output
