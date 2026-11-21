# Custom Pokemon card-front detector

> **Web integration update (2026-11-18):** The main website now uses this trained model under **Camera**, with continuous boxes and capture into rarity analysis. Start the app with `sh run.sh`; see [LIVE_CAMERA.md](../LIVE_CAMERA.md). Training-time statements about integration below describe the earlier training stage. The model weights and training/test metrics are unchanged.

This folder trains a **one-class YOLO11n object detector** on the images supplied in `../datasets/card_detector_photos`. Its output is the location of a card front and a confidence score. Pokemon, Trainer and Energy card fronts share class `0: card_front`. Card backs have empty labels and should be ignored.

The new weights are fine-tuned from the official Ultralytics `yolo11n.pt` COCO weights (transfer learning). This is custom supervised training; it is not training a network from random initialization. It does not classify rarity or identify a Pokemon. The existing rarity web app uses its separate processing pipeline.

## Files

- `models/card_front_yolo11n.pt`: custom model selected using validation performance.
- `runs/card_front_yolo11n/`: training configuration, epoch metrics, graphs, `best.pt` and `last.pt`. Use `last.pt` to resume a run interrupted before completion; completed checkpoints have optimizer state stripped.
- `dataset/`: EXIF-corrected image copies, YOLO labels, split manifest and dataset summary.
- `evaluation/metrics.json`: held-out test metrics, including separate handheld results.
- `evaluation/`: prediction examples and YOLO evaluation charts.
- `annotations_final.json`: full-card normalized boxes and front/back decisions.
- `audit/`: image contact sheets used to review the annotation proposals.
- `requirements.lock.txt`: exact installed training package versions.
- `train.py`, `evaluate.py`, `predict.py`, `prepare_dataset.py`: reproducible scripts.

The source photos and the web application's Python environment are preserved. Training uses the separate `../.venv-yolo` environment.

## Test on a picture

From Terminal:

```sh
cd 'path/to/Pokemon-card-rarity-detection'
.venv-yolo/bin/python training/yolo_card_detector/predict.py --source '/full/path/to/photo.jpg'
```

The annotated result is saved under `predictions/card_front/` inside this folder.

## Run continuously on the Mac camera

```sh
cd 'path/to/Pokemon-card-rarity-detection'
.venv-yolo/bin/python training/yolo_card_detector/predict.py --source 0
```

Allow camera access if macOS asks. Press **Q** in the video window to stop. This script opens a local OpenCV window. It does not modify or add continuous video to the Streamlit website. That requires a separate live-video integration.

## Train again or resume

```sh
cd 'path/to/Pokemon-card-rarity-detection'
.venv-yolo/bin/python training/yolo_card_detector/train.py --epochs 50 --name card_front_yolo11n_v2
```

Use a new run name to preserve the original experiment. Resume an interrupted run with:

```sh
.venv-yolo/bin/python training/yolo_card_detector/train.py --resume training/yolo_card_detector/runs/card_front_yolo11n/weights/last.pt
```

When retraining, `models/card_front_yolo11n.pt` is updated after success. The earlier run's weights remain available under `runs/`.

To rebuild the dataset in a **new copy** of this folder, remove the generated dataset from that new copy first and run `prepare_dataset.py`. The script refuses to overwrite a dataset to protect its split. Source images are never changed.

## How the method works

1. Correct the photos' EXIF orientation, then preserve aspect ratio while reducing copies to a maximum of 1280 pixels per side.
2. Annotate one tight, axis-aligned box around the entire physical front card. Rounded corners and tilted cards still use an enclosing rectangular box. Back images contain no target box.
3. Keep archive front/back pairs in the same split. Group visually near-identical archive fronts using a 63-bit DCT perceptual hash (Hamming distance <= 8). Remove exact duplicate images. Assign archive groups with a fixed deterministic hash, targeting 70/15/15 proportions.
4. Group all handheld views of each card together: six card identities train, two validate, two test. Repeat only training handheld inputs six times so their different conditions receive sufficient training exposure; each repeat receives independently sampled online augmentation. Repeats are not counted as additional unique photographs.
5. Resize and pad inputs to 640x640 during YOLO training. Apply rotation, translation, scale, shear, perspective, colour and mosaic augmentation only to training images. Do not mirror text with horizontal flips.
6. Fine-tune the pretrained backbone, feature-fusion neck and detection head for the single class. The backbone extracts patterns, the neck combines features at different scales, and the head predicts boxes and class scores. Training optimizes bounding-box, classification and distribution focal losses.
7. Select `best.pt` using validation performance. Evaluate the selected model on the untouched test set, reporting mAP50 and mAP50-95. Also report precision/recall at confidence 0.35 and IoU >= 0.5, with archive and handheld results separated. Do not tune thresholds using the test set.

Initial annotation proposals used OpenCV contours/minimum rectangles and ORB matching to known back designs. All source contact sheets were visually inspected, incorrect front boxes were corrected, and all 38 handheld boxes were manually positioned. These are project-prepared labels, not supplied human-certified ground truth; retain the annotation files and review sheets for further refinement.

## Limits of the experiment

Most supplied photos show a large card on a similar plain background. There are only 38 handheld photos, captured by one person in one room with one camera. Card-identity grouping reduces leakage but cannot provide an independent room/person/camera test. Same-design archive photos with larger visual differences may evade perceptual-hash grouping. A high archive test score is not proof of reliable webcam performance.

The handheld test contains only eight photos of two card identities; report the small count beside any percentage. Add separate webcam captures from new sessions, people, distances, lighting and backgrounds for a stronger evaluation. There are no supplied empty-room, phone or book negatives, so false alarms on those scenes remain unmeasured. No actual live camera is opened during automated training/evaluation.

Detection alone does not read the rarity symbol, straighten perspective exactly or extend the rarity library to older/Japanese sets. Those remain separate app stages.

Official references: [YOLO11 architecture and tasks](https://docs.ultralytics.com/models/yolo11/), [training settings](https://docs.ultralytics.com/modes/train/), [YOLO dataset format](https://docs.ultralytics.com/datasets/detect/).
