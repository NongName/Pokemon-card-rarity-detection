# Card-front YOLO training result

> **Web integration update (2026-11-18):** The main website now uses this trained model under **Camera**, with continuous boxes and capture into rarity analysis. Start the app with `sh run.sh`; see [LIVE_CAMERA.md](../LIVE_CAMERA.md). Training-time statements about integration below describe the earlier training stage. The model weights and training/test metrics are unchanged.

Custom checkpoint: `models/card_front_yolo11n.pt` (5.5 MB).

Fine-tuned YOLO11n from official COCO weights on the supplied front-card annotations. The custom weights differ from the pretrained checkpoint. The predicted class is **card_front**; card backs are negatives. This model locates fronts and does not classify rarity.

## Training

- Completed epochs: **47** (maximum 50; early-stopping patience 12).
- Best validation epoch: **35**, selected using mAP50-95.
- Best validation mAP50-95: **85.0%**.
- Device: **mps** (Apple M1 GPU).
- Recorded elapsed training/final-validation time: **363.2 minutes**, including long overnight pauses visible in the log. This is wall-clock elapsed time, not active GPU compute time. The first 44 epochs took about 53 minutes before the pauses.
- Input size: 640x640; batch size: 8; optimizer: AdamW; initial LR: 0.002.
- Unique images: **765 train / 150 validation / 121 test**. Training includes 115 repeated handheld entries with online augmentation, yielding 880 training entries.

## Held-out test

These are object-detection metrics, not rarity-classification accuracy.

| Metric | Result |
|---|---:|
| Test images | 121 |
| Front-card instances | 70 |
| Back-only negative images | 51 |
| mAP50 | 99.5% |
| mAP50-95 | 82.0% |
| Precision at confidence 0.35, IoU >= 0.5 | 100.0% |
| Recall at confidence 0.35, IoU >= 0.5 | 100.0% |

| Test subset | Fronts found | Missed fronts | Extra/incorrect boxes | Back images with false alarms |
|---|---:|---:|---:|---:|
| Archive | 62/62 | 0 | 0 | 0/51 |
| Handheld | 8/8 | 0 | 0 | Not measured (no handheld back negatives supplied) |

The handheld test has only **eight photos of two held-out card identities**. Photos share one room, camera and person with training. The archive photos also have similar backgrounds. These scores do **not** establish performance across arbitrary webcams, people, rooms, lighting or confusing objects. Inspect `evaluation/` for successes and failures. Ground truth was prepared and visually reviewed for this project; additional independent label review would strengthen the experiment.

The initial final-validation pass logged an NMS time-limit warning during an overnight pause. The chosen checkpoint was subsequently evaluated again while the Mac was awake, without changing its weights or tuning any settings. `evaluation_before_recheck/` preserves the original evaluation; `evaluation/` contains the verified test results and `validation_recheck.json` contains the fresh validation metrics.

## Use the detector

From the project root:

```sh
.venv-yolo/bin/python training/yolo_card_detector/predict.py --source '/full/path/to/photo.jpg'
```

For a continuous local camera preview (press Q to close):

```sh
.venv-yolo/bin/python training/yolo_card_detector/predict.py --source 0
```

No live camera was opened during automated verification. The Streamlit web app has not been changed to load this model or stream camera frames. See `README.md` for commands and `METHOD.md` for presentation/Q&A explanations.

## Evidence and reproducibility

- `dataset/manifest.json`: original source, split, group, normalized box, duplicate information and repeat index for each input.
- `dataset/summary.json`: actual counts and grouping limitations.
- `annotations_final.json` and `audit/`: prepared labels and review images.
- `runs/card_front_yolo11n/args.yaml` and `results.csv`: exact training arguments and per-epoch metrics.
- `evaluation/metrics.json` and `predictions.json`: machine-readable held-out evaluation.
- `requirements.lock.txt`: training package versions.
- `model_card.json`: training/evaluation provenance and checkpoint checksums.

The original dataset and existing web application files were preserved. The detector uses its own `.venv-yolo` environment.
