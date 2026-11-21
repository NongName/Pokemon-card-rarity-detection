"""Run with: python -m streamlit run app.py"""
import hashlib
import base64
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st

from tierlens.config import DEFAULT_INDEX, ROOT, TIERS
from tierlens.images import read_image
from tierlens.pipeline import analyze, json_result
from tierlens.reference import ReferenceIndex
from tierlens.symbols import lower_left_footer

st.set_page_config(page_title="TierLens · Pokémon rarity scanner", page_icon="◈", layout="wide")
cv2.setNumThreads(2)
st.markdown("""<style>
/* Keep the background image at 28% visibility for readable card content. */
.stApp {
    background-image: linear-gradient(rgba(10, 18, 20, .72), rgba(10, 18, 20, .72)), url("app/static/pokemon-background.webp");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}
[data-testid="stHeader"] {background:rgba(10, 18, 20, .7)}
[data-testid="stVerticalBlockBorderWrapper"] {background:rgba(16, 23, 25, .55)}
.block-container {max-width:1280px;padding-top:2.4rem}
h1 {letter-spacing:-.045em;font-weight:750!important}
[data-testid="stMetric"] {background:#192326;border:1px solid #2d3b3d;border-radius:14px;padding:16px}
[data-testid="stMetricValue"] {font-size:1.65rem}
.eyebrow {color:#a3e635;letter-spacing:.18em;font-size:12px;font-weight:700}
.intro {color:#a6b6b5;max-width:680px;font-size:17px;line-height:1.6}
[class*="st-key-card_preview_"] button {height:auto;padding:6px;background:transparent}
[class*="st-key-card_preview_"] button img {max-height:none!important;width:100%;height:auto;border-radius:8px}
[class*="st-key-card_preview_"] button p {margin:0;line-height:0}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading reference index…")
def load_index(path: str, generation: str):
    return ReferenceIndex(Path(path))


def show_image(image, caption=None):
    st.image(image, channels="BGR" if image.ndim == 3 else "RGB", caption=caption, width="stretch")


@st.cache_data(show_spinner=False)
def preview_image_url(path: str, modified_ns: int):
    image = read_image(Path(path))
    height, width = image.shape[:2]
    image = cv2.resize(image, (480, round(height * 480 / width)), interpolation=cv2.INTER_AREA)
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ValueError("Cannot create the card preview.")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def select_preview_card(card_id: str):
    # Callbacks run before the next script pass, so all dependent widgets
    # receive the selected card together, including a previously active filter.
    st.session_state["image_source"] = "Dataset example"
    st.session_state["example_rarity"] = "All tiers"
    st.session_state["dataset_card"] = card_id
    st.session_state["mode_Dataset example"] = "Scan — already cropped"
    st.session_state.pop("analysis", None)


def render_result(result):
    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.caption("DETECTED RARITY")
        st.subheader(result["tier"] or result["status"])
        if result["status"] in {"Branches agree", "Reference verified"}:
            st.success(result["status"])
        else:
            st.warning(result["status"])
        st.write(result["explanation"])
        st.caption(f"{result['source']} · {result['seconds']:.2f} seconds")
        st.download_button("Download result JSON", json.dumps(json_result(result), indent=2),
                           "tierlens-result.json", "application/json", width="stretch")
    with right:
        match = result["match"]
        if match and match["record"]:
            record = match["record"]
            st.markdown("**Matched card**" if match["strong"] else "**Best candidate — not verified**")
            st.write(f"{record['name']} · {record['card_id']} · {record['set_name']}")
            metrics = st.columns(3)
            metrics[0].metric("Inliers", match["inliers"])
            metrics[1].metric("Ratio", f"{match['inlier_ratio']:.0%}")
            metrics[2].metric("Coverage", f"{match['coverage']:.0%}")
            st.caption("These are matching measurements, not an accuracy probability.")
            if record.get("label_source"):
                st.caption("Rarity label source: " + record["label_source"])
        else:
            st.info("No verified reference card yet. Symbol-only estimates remain provisional.")
    st.markdown("**Follow the image-processing stages**")
    stages = st.tabs(["1 · Card outline", "2 · Perspective", "3 · Rarity symbol", "4 · Reference match"])
    with stages[0]:
        cols = st.columns(2)
        with cols[0]: show_image(result["geometry"]["outline"], result["geometry"]["method"])
        with cols[1]: show_image(result["geometry"]["edges"], "Canny edges before contour selection")
    with stages[1]:
        if result["geometry"]["card"] is not None:
            a, _ = st.columns([1, 2])
            with a:
                high = result["geometry"].get("high_resolution_card", result["geometry"]["card"])
                h, w = high.shape[:2]
                show_image(high, f"{w} × {h} px card crop")
                ok, encoded = cv2.imencode(".jpg", high, [cv2.IMWRITE_JPEG_QUALITY, 98])
                if ok:
                    st.download_button("Download card crop", encoded.tobytes(), "pokemon-card-crop.jpg", "image/jpeg")
            st.caption("Symbol reading uses the preserved crop. Reference matching uses a 630 × 880 px copy.")
        else:
            st.info("No card was rectified. Try scan mode if the input is already cropped.")
    with stages[2]:
        symbol = result["symbol"]
        if symbol:
            cols = st.columns([1, 2])
            with cols[0]:
                show_image(symbol["annotated"], "Detected symbol components")
                st.write(f"Shape: {symbol['shape'] or 'unknown'}")
                st.write(f"Count: {symbol['count'] or 'unknown'} · Colour: {symbol['color'] or 'unknown'}")
                st.caption(symbol["reason"])
            with cols[1]:
                if symbol.get("automatic"):
                    show_image(symbol["region_preview"], "Automatic crop in the card's lower-left footer")
                masks = st.columns(3)
                for col, (name, mask) in zip(masks, symbol["masks"].items()):
                    with col: show_image(mask, name.title() + " mask")
                with st.expander("Shape measurements and candidate rules"):
                    st.json({"features": symbol["features"], "hypotheses": symbol["hypotheses"]})
        elif result["geometry"]["card"] is not None:
            footer, _ = lower_left_footer(result["geometry"]["card"])
            show_image(footer, "Automatic lower-left crop")
            st.info("Hold the card straight so its corners can be verified before reading the symbol.")
    with stages[3]:
        if result["match"]:
            match = result["match"]
            st.write(match["reason"])
            if match["visualization"] is not None:
                show_image(match["visualization"], "Geometrically consistent ORB matches")
            st.dataframe([dict(card=c["record"]["name"], id=c["record"]["card_id"],
                               rarity=c["record"]["rarity"], inliers=c["inliers"],
                               inlier_ratio=round(c["inlier_ratio"], 3)) for c in match["candidates"]],
                         width="stretch", hide_index=True)
        else:
            st.info("Build the local reference index to enable card identification.")


index = None
manifest_file = DEFAULT_INDEX / "manifest.json"
if manifest_file.exists():
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        index = load_index(str(manifest_file.parent), manifest["generation"])
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Cannot load the reference library: {exc}. Restore or rebuild the local index.")

#st.markdown('<div class="eyebrow">POKÉMON TCG / COMPUTER VISION LAB</div>', unsafe_allow_html=True)
st.title("Detective Pokémon")
st.markdown('<p class="intro">Scan a card, inspect its rarity symbol.</p>', unsafe_allow_html=True)
if index and index.records:
    records_by_id = {record["card_id"]: record for record in index.records}
    if (st.session_state.get("preview_generation") != index.manifest["generation"]
            or "preview_card_ids" not in st.session_state):
        st.session_state["preview_card_ids"] = random.SystemRandom().sample(
            list(records_by_id), k=min(3, len(records_by_id)))
        st.session_state["preview_generation"] = index.manifest["generation"]
    #st.caption("Click a card to try it · Random picks from your dataset")
    for slot, (column, card_id) in enumerate(zip(st.columns(3), st.session_state["preview_card_ids"])):
        record = records_by_id[card_id]
        with column:
            with st.container(border=True):
                try:
                    path = index.root / record["path"]
                    url = preview_image_url(str(path), path.stat().st_mtime_ns)
                    selected = (st.session_state.get("image_source") == "Dataset example"
                                and st.session_state.get("dataset_card") == card_id)
                    name = record["name"].replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
                    st.button(f"![Select {name}]({url})", key=f"card_preview_{slot}",
                              help=f"Select {record['name']} from the dataset",
                              type="primary" if selected else "secondary", width="stretch",
                              on_click=select_preview_card, args=(card_id,))
                except (OSError, ValueError):
                    st.warning("Card image unavailable")
                st.write(record["name"])
else:
    st.info("Card previews will appear when the reference library is available.")

scan_tab, library_tab = st.tabs(["Scan a card", "Reference library"])
with scan_tab:
    controls, preview = st.columns([1.15, 1], gap="large")
    image_data = None
    with controls:
        st.subheader("Start with a card image")
        source = st.radio("Image source", ["Upload photo", "Camera", "Dataset example"],
                          horizontal=True, key="image_source")
        if source == "Upload photo":
            uploaded = st.file_uploader("Upload a JPG, PNG or WebP", type=["jpg", "jpeg", "png", "webp"])
            if uploaded: image_data = uploaded.getvalue()
        elif source == "Camera":
            st.caption("Use START in the live preview. The trained detector finds card fronts continuously.")
            st.caption("Rarity lookup currently supports the English Scarlet & Violet and Chaos Rising reference library.")
            camera_capture = st.session_state.get("camera_capture")
            if camera_capture:
                image_data = camera_capture["image_data"]
        elif index:
            tier_filter = st.selectbox("Example rarity", ["All tiers", *TIERS], key="example_rarity")
            choices = [r for r in index.records if tier_filter == "All tiers" or r["rarity"] == tier_filter]
            if choices:
                choices_by_id = {record["card_id"]: record for record in choices}
                selected_id = st.selectbox("Choose a reference card", list(choices_by_id),
                    format_func=lambda card_id: f"{choices_by_id[card_id]['name']} · {card_id}",
                    key="dataset_card")
                try:
                    image_data = (index.root / choices_by_id[selected_id]["path"]).read_bytes()
                except OSError as exc: st.error(f"Reference image missing: {exc}")
            st.caption("Dataset examples demonstrate the pipeline. They are not a held-out accuracy test.")
        else:
            st.info("Dataset examples will be available after the local reference index is built.")
        mode_key = f"mode_{source}"
        if mode_key not in st.session_state:
            st.session_state[mode_key] = ("Scan — already cropped" if source == "Dataset example"
                                          else "Photo — find card corners")
        mode_label = ("Photo — find card corners" if source == "Camera" else
                      st.radio("Input format", ["Photo — find card corners", "Scan — already cropped"],
                               index=None, key=mode_key))
        mode = "scan" if mode_label.startswith("Scan") else "photo"
        st.caption("The symbol area is cropped automatically from the card's lower-left footer after you click Analyze.")
        with st.expander("Analysis settings"):
            shortlist = st.slider("Reference candidates to verify", 10, 100, 35, 5)
            rotate = st.selectbox("Rotate input clockwise", [0, 90, 180, 270])
        roi = None
        clicked = st.button("Re-analyze captured card" if source == "Camera" else "Analyze card →",
                            type="primary", disabled=image_data is None, width="stretch")
        st.caption("For best results: one card, all corners visible, sharp focus and no direct glare.")
    with preview:
        if source == "Camera":
            from tierlens.live_camera_ui import render_live_camera
            render_live_camera()
        st.markdown("**Captured frame for rarity analysis**" if source == "Camera" else "**Input preview**")
        decoded = None
        if image_data:
            try:
                decoded = read_image(image_data)
                if rotate and source != "Camera":
                    decoded = cv2.rotate(decoded, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotate])
                st.image(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), width=330)
            except ValueError as exc: st.error(str(exc))
        else:
            with st.container(border=True):
                st.markdown("### ◈ Your card goes here")
                st.write("Start the camera above and choose Analyze detected card." if source == "Camera"
                         else "Upload a photo or try a card from the reference library.")
                st.caption("Common · Uncommon · Rare · Double Rare · Ultra Rare · Illustration Rare · Special Illustration Rare · Hyper Rare")
    camera_request = st.session_state.pop("camera_analyze_requested", False)
    clicked = clicked or (source == "Camera" and camera_request)
    signature = hashlib.sha256(image_data or b"").hexdigest() + str((source, mode, roi, shortlist, rotate,
        index.manifest["generation"] if index else None,
        st.session_state.get("camera_capture", {}).get("box") if source == "Camera" else None))
    if clicked and decoded is not None:
        try:
            with st.spinner("Finding the card, reading symbols and checking references…"):
                if source == "Camera":
                    from tierlens.camera_geometry import detected_geometry
                    camera_started = time.monotonic()
                    capture = st.session_state["camera_capture"]
                    geometry = detected_geometry(decoded, capture["box"], capture["confidence"], rotate)
                    result = analyze(decoded, index, mode, roi, shortlist, geometry=geometry)
                    result["seconds"] = round(time.monotonic() - camera_started, 3)
                elif mode == "photo":
                    from tierlens.live_camera_ui import load_detector
                    from tierlens.card_detector import MODEL_PATH
                    from tierlens.camera_geometry import photo_geometry
                    photo_started = time.monotonic()
                    detector = load_detector(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
                    geometry = photo_geometry(decoded, detector)
                    result = analyze(decoded, index, mode, roi, shortlist, geometry=geometry)
                    result["seconds"] = round(time.monotonic()-photo_started, 3)
                else:
                    result = analyze(decoded, index, mode, roi, shortlist)
            st.session_state["analysis"] = (signature, result)
        except (ValueError, OSError, RuntimeError, ImportError, cv2.error) as exc:
            st.error(f"Analysis failed: {exc}")
    cached = st.session_state.get("analysis")
    if cached and cached[0] == signature:
        render_result(cached[1])

with library_tab:
    st.subheader("Your local reference collection")
    if index:
        st.caption("The configured Scarlet & Violet sets and Chaos Rising are indexed. Unsupported rarity labels are retained so matches can be flagged as out of scope.")
        a, b = st.columns([2, 1])
        search = a.text_input("Search by name, card ID or set")
        rarity = b.selectbox("Rarity filter", ["All", *TIERS, "Unlabelled", "Outside project tiers"])
        filtered = [r for r in index.records if search.lower() in f"{r['name']} {r['card_id']} {r['set_name']}".lower()
                    and (rarity == "All" or r["rarity"] == rarity or
                         (rarity == "Unlabelled" and not r["rarity"]) or
                         (rarity == "Outside project tiers" and r["rarity"] and r["rarity"] not in TIERS))]
        st.caption(f"{len(filtered):,} cards")
        page = st.number_input("Page", 1, max(1, (len(filtered)+11)//12), 1)
        cards = filtered[(page-1)*12:page*12]
        for start in range(0, len(cards), 4):
            for col, record in zip(st.columns(4), cards[start:start+4]):
                with col:
                    try: show_image(index.image(record))
                    except ValueError: st.warning("Image file unavailable")
                    st.write(record["name"])
                    st.caption(f"{record['card_id']} · {record['rarity'] or 'Unlabelled'}")
        with st.expander("Dataset coverage"):
            st.json({"indexed": len(index.records), "labeled": index.manifest["labeled_cards"],
                     "rarities": dict(Counter(r["rarity"] or "Unlabelled" for r in index.records)),
                     "skipped_corrupt_images": index.manifest["failures"], **index.manifest["summary"]})
        labels_file = DEFAULT_INDEX / "labels.csv"
        if labels_file.exists():
            st.download_button("Download reference labels CSV", labels_file.read_bytes(), "tierlens-labels.csv", "text/csv")
    else:
        st.info("The reference library will be available after the local index is built.")

with st.expander("How TierLens works", expanded=True):
    st.markdown("""
1. **Locate:** camera and photo uploads use the custom YOLO11n card-front detector. Uploads can fall back to contours when no box is found.
2. **Rectify:** find outer contours or intersect long edge lines. Warp from original pixels, preserving detail up to a 2,400 px long side. Use a separate 630 × 880 copy for matching. Unverified corners skip symbol rules.
3. **Read:** crop the footer; isolate black, silver and gold components in HSV; measure shape and count.
4. **Cross-check:** shortlist references by layout, then verify ORB matches with RANSAC and independent artwork evidence.
5. **Decide:** use a strong, unambiguous labelled match; otherwise show the symbol estimate as provisional or return uncertain.

The symbol branch uses the independently rectified card, so it can disagree with the reference branch.
Glare, foil colour, tiny symbols, cropped corners and similar artwork can cause errors.
Thresholds need tuning on development photos; the held-out test set must stay untouched.
    """)
