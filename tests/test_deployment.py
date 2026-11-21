"""Deployment boundaries that should remain true when the app changes."""
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from tierlens.config import DEFAULT_INDEX
from tierlens.reference import ReferenceIndex

ROOT = Path(__file__).resolve().parents[1]


def test_reference_paths_do_not_depend_on_launch_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    index = ReferenceIndex(DEFAULT_INDEX)
    assert index.root == (ROOT / "datasets/pokemon").resolve()
    assert all((index.root / r["path"]).is_file() for r in index.records)


def test_public_app_omits_server_folder_evaluation():
    at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=45)
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Scan a card", "Reference library"]
    assert not any(t.label == "Folder containing the paths in your CSV" for t in at.text_input)


def test_live_camera_leaves_ice_configuration_to_library():
    from types import SimpleNamespace
    from tierlens.live_camera_ui import render_live_camera
    context = SimpleNamespace(video_processor=None, state=SimpleNamespace(playing=False))
    with patch("tierlens.live_camera_ui.load_detector", return_value=object()), \
         patch("tierlens.live_camera_ui.render_camera_status"), \
         patch("streamlit_webrtc.webrtc_streamer", return_value=context) as streamer:
        render_live_camera()
    assert "rtc_configuration" not in streamer.call_args.kwargs
