> This document describes the original local research workspace. For this portable deployment copy, follow the root [README](../README.md). The public copy omits local CSV evaluation controls and uses remote-camera STUN/TURN defaults. No virtual environment, raw training photos, or old reports are included.

# Folder guide

The project root is `path/to/Pokemon-card-rarity-detection`.

## Everyday use

- Start: double-click `START_WEB.command` or run `sh run.sh` in the project folder.
- Website: <http://localhost:8501>.
- Web interface: `app.py`.
- Background/font assets: `static/`.
- Current app environment: `.venv-web/` (hidden in Finder).
- Server log when started by the project setup: `.cache/logs/web.log`.
- Saved server process details: `.cache/runtime/server.json`.
- Old backups: `archive/backups/`.

The launcher stays in the project root. Keep the environments at their original paths because installed executable scripts refer to them by absolute path. A manually launched Terminal session displays logs in that Terminal; the saved server-state file describes the background instance created during organization.

## Application code

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit layout, inputs, results and evaluation controls |
| `tierlens/config.py` | Project paths, supported sets and rarity tiers |
| `tierlens/card_detector.py` | Load the active YOLO card-front model |
| `tierlens/live_camera_ui.py` | Camera controls and browser video connection |
| `tierlens/camera_processor.py` | Continuous detection and captured frames |
| `tierlens/camera_geometry.py` | Outer corners and detector-guided perspective correction |
| `tierlens/images.py` | Image loading and perspective warping |
| `tierlens/symbols.py` | Automatic symbol cropping and shape/colour/count rules |
| `tierlens/reference.py` | Reference indexing, ORB and RANSAC matching |
| `tierlens/pipeline.py` | Combine symbol and reference decisions |
| `tierlens/evaluation.py` | Evaluate labelled photographs |

## Data and models

- `datasets/pokemon/`: original reference archive. The configured sets supply 2,766 indexed cards, including 122 Chaos Rising scans. Many other archive images are outside the configured scope.
- `datasets/card_detector_photos/`: original photographs used to prepare YOLO training/evaluation data. Fronts are positive; backs are negatives.
- `training/yolo_card_detector/dataset/`: prepared YOLO images, labels, split manifest and data configuration.
- `models/card_front_yolo11n.pt`: active custom-trained detector.
- `models/card_front_chaos_yolo11n.pt`: additional Chaos Rising fine-tune, kept for comparison.
- `data/index/`: generated lookup descriptors, labels CSV and manifest.
- `data/metadata/`: cached card names and rarity labels.

Original images and weights are preserved. The index's dataset-root path and the prepared YOLO `data.yaml` have been updated. Old YOLO label caches containing previous absolute paths are archived so YOLO can regenerate them. Historical run arguments and logs retain their original paths as provenance; use the updated scripts for new runs.

## Results and documentation

See [the reports index](../reports/README.md) for current screenshots and experiment results. The older design previews and backups are in `archive/`; they are not part of the app's runtime.

The [detailed guide](PROJECT_GUIDE.md), [camera guide](LIVE_CAMERA.md), and [Chaos Rising/crop notes](REFINEMENT_AND_CHAOS.md) contain the full technical explanations. The training folder has its own `README.md`, `METHOD.md`, and `RESULTS.md`.

## Commands from the project root

```sh
# Start the app
sh run.sh

# Run the automated checks
.venv-web/bin/python -m pytest -q tests

# Rebuild the reference lookup index (does not train a neural model)
.venv-web/bin/python -m tierlens.cli build-index

# Analyze a photo through the same detector-guided workflow
.venv-web/bin/python -m tierlens.cli predict "/path/to/card.jpg"

# Review training/evaluation command options without starting a run
.venv-web/bin/python training/yolo_card_detector/train.py --help
.venv-web/bin/python training/yolo_card_detector/evaluate.py --help
```

`train.py` publishes its best checkpoint to the active model path, matching its existing behavior. Review training changes and back up the active weight before deliberately launching a new training run. `train_chaos.py` writes a separate experiment directory and does not overwrite the active model automatically.

## Sharing or submission

Include the code, documentation, dependency files, selected trained weights and the data needed to reproduce your submission. Python environments and temporary caches are local installation artifacts. Training photos, reference images, model files and generated results are deliberately excluded from Git by default; adding this project to GitHub alone does not upload them. For a complete ZIP or deployment, include or provide the required data/model files separately.
