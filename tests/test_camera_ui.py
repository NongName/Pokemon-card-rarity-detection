from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import pytest
from streamlit.testing.v1 import AppTest

from tierlens.config import DEFAULT_INDEX
from tierlens.reference import ReferenceIndex


@pytest.mark.skipif(not (DEFAULT_INDEX / "manifest.json").exists(), reason="Local reference library required")
def test_camera_capture_reaches_rarity_and_dataset_previews_still_select():
    # AppTest does not implement real WebRTC sessions. Browser verification exercises
    # the actual component; here mock just its transport to test Streamlit state flow.
    context = SimpleNamespace(video_processor=None, state=SimpleNamespace(playing=False))
    app = Path(__file__).resolve().parents[1] / "app.py"
    with patch("streamlit_webrtc.webrtc_streamer", return_value=context), \
         patch("tierlens.live_camera_ui.load_detector", return_value=object()):
        at = AppTest.from_file(str(app)).run(timeout=45)
        assert not at.exception
        at.radio(key="image_source").set_value("Camera").run(timeout=45)
        assert not at.exception
        assert not any(s.label in {"Symbol horizontal range", "Symbol vertical range"} for s in at.slider)
        assert at.button(key="analyze_live_card").disabled
        index = ReferenceIndex(DEFAULT_INDEX)
        record = next(r for r in index.records if r["rarity"] == "Common")
        image = index.image(record)
        ok, encoded = cv2.imencode(".jpg", image)
        assert ok
        h, w = image.shape[:2]
        at.session_state["camera_capture"] = dict(image_data=encoded.tobytes(),
            box=(0, 0, w, h), confidence=.95, sequence=1)
        at.session_state["camera_analyze_requested"] = True
        at.run(timeout=45)
        assert not at.exception
        assert at.session_state["analysis"][1]["status"] != "Card not found"
        assert at.session_state["analysis"][1]["tier"] == "Common"
        at.button(key="card_preview_0").click().run(timeout=45)
        assert not at.exception
        assert at.radio(key="image_source").value == "Dataset example"
