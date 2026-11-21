> This document describes the original local research workspace. For this portable deployment copy, follow the root [README](../README.md). The public copy omits local CSV evaluation controls and uses remote-camera STUN/TURN defaults. No virtual environment, raw training photos, or old reports are included.

# Live YOLO camera in Detective Pokemon

## Open the website

```sh
cd 'path/to/Pokemon-card-rarity-detection'
sh run.sh
```

Open **http://localhost:8501** and select **Camera** under Image source. Press **START** in the live preview and allow browser camera access. No microphone is requested.

Your custom `card_front_yolo11n.pt` model draws boxes continuously around card fronts. Hold one card steady with its corners visible, then choose **Analyze detected card**. This freezes the latest detected frame and sends the card crop to the existing rarity pipeline. The live preview continues running. Use **STOP** to release the camera. **Re-analyze captured card** explicitly reuses the frozen image after adjusting rotation or matching settings.

With several cards visible, the highest-confidence front is selected. Lower Detection confidence if cards are missed, or raise it if unrelated objects are detected. Its default is 0.35, the same operating threshold used in the detector's test report.

YOLO detects fronts across card designs; the rarity library still covers the configured English Scarlet & Violet sets. An older card may be detected correctly while rarity remains unverified or provisional.

## How the camera pipeline works

1. The browser sends video frames over a local WebRTC connection; Python does not open a server-side webcam.
2. `CardDetector` loads the custom single-class checkpoint once and uses Apple MPS when available, otherwise CPU. Shared model calls are serialized with a lock.
3. Each browser session gets its own `CardCameraProcessor`. It processes the latest queued frame, overlays boxes, and stores an unannotated copy for capture. Audio is disabled.
4. A separate Streamlit fragment updates detection status twice per second without remounting the video component. A disappeared card immediately clears the capture candidate. Frames older than 1.5 seconds and stopped streams cannot supply a new capture.
5. Clicking Analyze reads a fresh snapshot, then crops the detected box with a 6% margin. Contours are used to refine the corners only when they agree sufficiently with the YOLO box. The card is rectified to 630x880.
6. After you click Analyze, the app automatically searches the card’s lower-left footer and crops a compact circle, diamond or star group. No crop-coordinate sliders are shown. If no clear group is found, the footer area is shown with an uncertain symbol result. This locates the crop from image content, without using the winning reference label.
7. If corners cannot be verified, the YOLO rectangle is still passed to reference matching. Symbol rules are skipped because a rectangle alone does not prove that the footer is aligned correctly. The result explains this limitation.
8. Existing reference verification and rarity decisions operate on the frozen crop. Camera YOLO detection does not itself predict rarity.

Uploads, dataset examples and the evaluation CSV path retain their existing image-processing workflow. No retraining or model-weight changes are made by opening the website.

## Environment and dependencies

`run.sh` prefers `.venv-web`, which contains Streamlit, streamlit-webrtc, Ultralytics, PyTorch, PyAV and the existing image-processing packages. The earlier `.venv` and `.venv-yolo` environments remain available. If you manually run the old `.venv` and the camera reports missing dependencies, use `sh run.sh` instead.

For a fresh web environment:

```sh
python3 -m venv .venv-web
.venv-web/bin/python -m pip install -r requirements.txt
sh run.sh
```

The checkpoint must exist at `models/card_front_yolo11n.pt`. The loader rejects generic object-detection weights instead of silently replacing your custom detector. The original development `requirements.lock.txt` (not a portable install file) records the environment used for verification; Playwright is a test dependency and is not needed to run the website.

## Connection help

Use **localhost on the same Mac**. Allow camera access for this site and close other applications using the camera if connection fails. If the page was already open during the update, refresh it once. A stopped camera or an empty/back-only frame disables Analyze detected card; a previously frozen image can still be explicitly re-analyzed.

This configuration uses host ICE candidates and no external STUN/TURN server. Remote deployment needs HTTPS and an appropriate ICE/STUN/TURN configuration for its network; opening a plain HTTP LAN address is insufficient for browser camera access. The update does not publish the app or expose it outside localhost.

## Verification

- 32 automated processing/UI checks, including lost cards, expired frames, stop-during-inference, model failure, crop validation, rotation, symbol gating, capture state and dataset-preview selection.
- Real model + video callback checks on all eight held-out handheld card photos; explicit back and empty-frame checks.
- Chromium browser test with prerecorded video substituted for the webcam: START, live overlay, capture into rarity analysis, clearing on back/empty frames, and STOP.
- See `reports/camera_verification/` for browser-test evidence and preview images. No real webcam was opened during automated testing.

The detector's dataset test scores are in `training/yolo_card_detector/RESULTS.md`. The prerecorded browser test verifies integration, not general accuracy on new cameras or rooms.

## November 18: corner and Chaos Rising update

Uploads and camera captures now share detector-guided outer contour/line refinement. The original-resolution image is warped once (up to 2,400 px long side); symbol rules read this crop. ORB retrieval uses a separate 630 × 880 copy. Download the crop in the Perspective tab. The reference library includes all 122 Chaos Rising cards. See [REFINEMENT_AND_CHAOS.md](REFINEMENT_AND_CHAOS.md) for the new fine-tune, model selection and limitations. Earlier detector scores above describe the original checkpoint.
