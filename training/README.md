# Training

`yolo_card_detector/` contains the custom YOLO11n detector's training scripts, reviewed annotations, prepared dataset splits, checkpoints and original experiment documentation.

Run commands from the project root, for example:

```sh
.venv-web/bin/python training/yolo_card_detector/train.py --help
.venv-web/bin/python training/yolo_card_detector/evaluate.py --help
```

Raw photos are in `datasets/card_detector_photos/`, reference scans are in `datasets/pokemon/`, deployed weights are in `models/`, and the latest Chaos Rising comparison is in `reports/chaos_finetune/`.
