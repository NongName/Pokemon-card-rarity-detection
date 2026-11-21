from fractions import Fraction
import threading

import av
import cv2
import numpy as np
import pytest

from tierlens.card_detector import Detection
from tierlens.camera_processor import CardCameraProcessor
from tierlens.camera_geometry import detected_geometry
from tierlens.pipeline import analyze


def frame(value=0):
    result = av.VideoFrame.from_ndarray(np.full((100, 160, 3), value, np.uint8), format="bgr24")
    result.pts = 123
    result.time_base = Fraction(1, 90000)
    return result


class StubDetector:
    def __init__(self):
        self.detections = [Detection((20, 10, 90, 95), .88)]

    def detect(self, image, confidence):
        return self.detections


def test_frame_keeps_timing_and_snapshot_is_unannotated_and_copied():
    processor = CardCameraProcessor(StubDetector())
    output = processor.recv(frame())
    assert output.pts == 123 and output.time_base == Fraction(1, 90000)
    snapshot = processor.get_snapshot()
    assert not snapshot.image.any()  # Overlay pixels must never enter rarity analysis.
    assert output.to_ndarray(format="bgr24").any()
    snapshot.image[:] = 255
    assert not processor.get_snapshot().image.any()


def test_lost_card_expires_instead_of_reusing_last_positive():
    detector = StubDetector()
    processor = CardCameraProcessor(detector)
    processor.recv(frame())
    assert processor.get_snapshot() is not None
    detector.detections = []
    processor.recv(frame())
    assert processor.get_snapshot() is None


def test_expired_and_stopped_frames_cannot_be_captured():
    now = [100.]
    processor = CardCameraProcessor(StubDetector(), clock=lambda: now[0])
    processor.recv(frame())
    now[0] += 2
    assert processor.get_snapshot() is None
    processor.recv(frame())
    processor.on_ended()
    assert processor.get_snapshot() is None


def test_stop_during_inference_invalidates_that_inflight_frame():
    entered, finish = threading.Event(), threading.Event()
    class SlowDetector(StubDetector):
        def detect(self, image, confidence):
            entered.set()
            assert finish.wait(3)
            return self.detections
    processor = CardCameraProcessor(SlowDetector())
    worker = threading.Thread(target=lambda: processor.recv(frame()))
    worker.start()
    assert entered.wait(3)
    processor.on_ended()
    finish.set()
    worker.join(3)
    assert not worker.is_alive() and processor.get_snapshot() is None


def test_inference_failure_clears_previous_detection():
    detector = StubDetector()
    processor = CardCameraProcessor(detector)
    processor.recv(frame())
    def broken(*args):
        raise RuntimeError("Test detector unavailable")
    detector.detect = broken
    processor.recv(frame())
    assert processor.get_snapshot() is None
    assert "unavailable" in processor.status()["error"]


def test_bbox_fallback_keeps_card_and_skips_unverified_symbol_rules(monkeypatch):
    image = np.full((300, 400, 3), 160, np.uint8)
    geometry = detected_geometry(image, (100, 30, 270, 270), .9)
    assert geometry["card"].shape[:2] == (880, 630)
    assert geometry["perspective_verified"] is False
    def should_not_run(*args):
        raise AssertionError("Symbol rules need verified card alignment")
    monkeypatch.setattr("tierlens.pipeline.analyze_symbols", should_not_run)
    result = analyze(image, geometry=geometry)
    assert result["status"] == "Uncertain"
    assert result["symbol"] is None
    assert "Perspective" in result["explanation"]


def test_bbox_fallback_can_still_verify_a_reference():
    geometry = detected_geometry(np.full((300, 400, 3), 160, np.uint8), (100, 30, 270, 270), .9)
    class Index:
        def match(self, card, shortlist):
            return dict(strong=True, record=dict(name="Known card", rarity="Common"))
    result = analyze(np.zeros((300, 400, 3), np.uint8), Index(), geometry=geometry)
    assert result["tier"] == "Common" and result["source"] == "Reference match"


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_yolo_crop_refines_real_four_corner_rectangle(rotation):
    image = np.full((700, 900, 3), 25, np.uint8)
    cv2.rectangle(image, (300, 120), (550, 500), (230, 230, 230), -1)
    geometry = detected_geometry(image, (299, 119, 552, 502), .9, rotation)
    assert geometry["perspective_verified"]
    assert geometry["corners"] is not None


@pytest.mark.parametrize("box", [(0, 0, 0, 0), (float('nan'), 1, 20, 30), (1, 2, 3)])
def test_invalid_and_tiny_boxes_fail_clearly(box):
    with pytest.raises(ValueError):
        detected_geometry(np.zeros((100, 160, 3), np.uint8), box, .9)
