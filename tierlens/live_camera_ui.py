"""Streamlit controls for browser camera video and a frozen detection snapshot."""
import cv2
import streamlit as st

from .card_detector import MODEL_PATH, CardDetector


@st.cache_resource(show_spinner="Loading your trained card detector…")
def load_detector(path: str, modified_ns: int):
    return CardDetector(path)


def render_live_camera():
    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
        from .camera_processor import CardCameraProcessor
        detector = load_detector(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except (ImportError, FileNotFoundError, ValueError, RuntimeError) as exc:
        st.error(f"Cannot start the card detector: {exc}")
        st.info("Start the app with sh run.sh to use the camera environment. See docs/LIVE_CAMERA.md for setup.")
        return
    st.markdown("**Live card detection**")
    st.caption("Press START and allow camera access. Boxes appear on card fronts automatically.")
    confidence = st.slider("Detection confidence", .15, .85, .35, .05,
                           key="live_detection_confidence",
                           help="Lower this if cards are missed; raise it if other objects are detected.")
    context = webrtc_streamer(
        key="pokemon-card-front-camera", mode=WebRtcMode.SENDRECV,
        # Use streamlit-webrtc STUN defaults and optional TURN credentials from the environment.
        media_stream_constraints={"video": {"width": {"ideal": 1920},
            "height": {"ideal": 1080}, "frameRate": {"ideal": 15, "max": 20}}, "audio": False},
        video_processor_factory=lambda: CardCameraProcessor(detector),
        async_processing=True, media_toggle_controls=False,
        video_html_attrs={"autoPlay": True, "playsInline": True, "muted": True,
                          "style": {"width": "100%", "maxHeight": "520px"}},
    )
    if context.video_processor:
        context.video_processor.set_confidence(confidence)
    render_camera_status(context)


@st.fragment(run_every=.5)
def render_camera_status(context):
    # Poll worker state without remounting the WebRTC iframe during negotiation.
    processor = context.video_processor
    if processor and not context.state.playing:
        processor.clear()
    snapshot = processor.get_snapshot() if processor and context.state.playing else None
    state = processor.status() if processor else {}
    if state.get("error"):
        st.error("Card detection failed: " + state["error"])
    elif snapshot:
        st.success(f"Card front detected · {snapshot.detection.confidence:.0%} confidence")
    elif context.state.playing:
        st.info("Looking for a card front… Keep the whole card visible and avoid glare.")
    else:
        st.caption("Camera is stopped. Use START above to begin.")
    if st.button("Analyze detected card →", key="analyze_live_card", type="primary",
                 disabled=snapshot is None, width="stretch"):
        # Read again at click time, rather than freezing the previous UI poll's frame.
        fresh = processor.get_snapshot() if context.state.playing else None
        if fresh is None:
            st.warning("The card left the camera view. Hold it still and try again.")
            return
        ok, encoded = cv2.imencode(".jpg", fresh.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            st.error("Cannot capture this frame. Try again.")
            return
        st.session_state["camera_capture"] = dict(image_data=encoded.tobytes(),
            box=fresh.detection.box, confidence=fresh.detection.confidence,
            sequence=fresh.sequence)
        st.session_state["camera_analyze_requested"] = True
        st.rerun()
    st.caption("Rarity analysis uses a frozen frame. With several cards, the highest-confidence card is selected.")
    st.caption("Camera not connecting? Allow camera access and close other camera apps. Remote access requires HTTPS and may require a TURN relay configured by the app owner.")
