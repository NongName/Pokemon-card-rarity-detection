# Explaining the custom detector

> **Web integration update (2026-11-18):** The main website now uses this trained model under **Camera**, with continuous boxes and capture into rarity analysis. Start the app with `sh run.sh`; see [LIVE_CAMERA.md](../LIVE_CAMERA.md). Training-time statements about integration below describe the earlier training stage. The model weights and training/test metrics are unchanged.

## What was trained?

We fine-tuned **YOLO11n** with **Ultralytics and PyTorch** to locate a Pokemon TCG **card front**. OpenCV helped propose annotation boxes and provides the optional local camera preview. OpenCV is not the neural network being trained. TensorFlow is not used.

The initial network was pretrained on COCO. Its detection head was adapted from 80 classes to one class, `card_front`. The training log records 493 of 499 checkpoint items transferred. The network has **approximately 2.6 million parameters**. Most parameters are updated during fine-tuning; the DFL projection layer remains fixed as part of the standard implementation.

This is transfer learning: start with useful visual features, then update weights using our own labeled card photos. The resulting `models/card_front_yolo11n.pt` is a new custom checkpoint. It is not the unchanged generic pretrained detector, and it is not a model trained entirely from scratch.

## Architecture

At a 640-pixel training input size:

1. **Backbone:** convolution and C3k2 blocks learn edges, textures and increasingly complex card patterns. SPPF gathers information across a larger area. C2PSA adds attention to feature processing.
2. **Neck:** upsampling, concatenation and downsampling combine coarse semantic information with finer spatial detail. This helps find cards at different sizes.
3. **Detection head:** uses three feature scales (80x80, 40x40 and 20x20) to predict card locations and a front-card class score. YOLO11 uses an anchor-free detection formulation. Standard postprocessing suppresses overlapping duplicate predictions.

The prediction is an axis-aligned bounding rectangle. A diagonal card's box includes some background at its corners. The network does not predict the four precise corners required for a perspective transform. A later OpenCV or corner-estimation stage can refine this crop.

## Data and labels

The supplied folder contains 1,038 images: 594 fronts and 444 backs before duplicate removal. One duplicate front and one duplicate back were excluded, leaving **1,036 unique images**.

Fronts receive one full-card box. Pokemon, Trainer and Energy cards all count as valid TCG fronts. Backs have empty labels and act as negative examples, rather than a second predicted class.

The actual split is **765 train / 150 validation / 121 test** unique images. The archive split uses grouped deterministic hashing, so its final percentages are approximate rather than exactly 70/15/15. Front/back pairs share an archive group. Near-identical front artwork is grouped with perceptual hashing. The 38 handheld photos are grouped by card identity: 23 train, 7 validation and 8 test.

Training handheld photos repeat six times with independent online augmentation. Therefore there are 880 training input entries but only 765 unique training photographs. This increases the influence of real handheld conditions; it does not create new independent observations. Validation and test images are not repeated or augmented.

## Learning and model selection

- Input: letterboxed 640x640 RGB images (aspect ratio preserved).
- Batch: 8. Maximum epochs: 50. Early-stopping patience: 12.
- Device: Apple M1 GPU through PyTorch MPS; workers: 0.
- Optimizer selected by Ultralytics: AdamW, initial learning rate 0.002, momentum/beta1 0.9, weight decay 0.0005.
- Training augmentation: colour changes, rotation up to 35 degrees, scale, translation, shear, perspective and mosaic. Text mirroring is disabled.
- Losses: bounding-box localization loss, class loss and distribution focal loss. These reward accurate edges, correct front-card predictions and better coordinate estimates.
- The best model is selected using validation performance. The test set is evaluated after selection and is not used to adjust training settings.

A seed is recorded, but MPS reports some operations without deterministic implementations. Repeating the run can produce slightly different results even on the same machine.

## Reading the results

- **Precision:** of predicted card boxes, how many match a labeled front? Extra boxes and boxes on backs count as false positives.
- **Recall:** of labeled fronts, how many were detected? Missed fronts count as false negatives.
- **IoU:** overlap between predicted and labeled boxes. A detection can find the right card but have poor IoU if the box cuts off the border or includes too much background.
- **mAP50:** average precision with IoU at least 0.50.
- **mAP50-95:** averages over stricter IoU thresholds from 0.50 to 0.95. It is more sensitive to precise box placement.
- The custom fixed-threshold report uses confidence **0.35** and IoU **0.50**, and separates archive and handheld samples.

Always show sample counts beside percentages. The handheld test has only eight photos of two different card identities, from the same person, camera and room as training. It cannot establish reliability across different webcams, people or environments. The archive data also has repeated backgrounds. The labels are project-prepared and visually reviewed, not independently certified ground truth.

## How this fits the rarity app

The intended sequence is **live camera frame -> custom YOLO front-card box -> card crop/corner refinement -> perspective correction -> existing rarity analysis**.

This task creates and evaluates the card detector and includes a standalone continuous camera preview script. The Streamlit web app still needs live-video integration before it can run that sequence continuously. YOLO does not automatically learn card rarity, card identity, prices, authenticity or condition from the front-card localization labels.

For stronger project evidence, collect additional webcam photos from new sessions and backgrounds, include empty scenes and confusing rectangular objects, and reserve an independent camera test set.

References: [official YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/), [training arguments](https://docs.ultralytics.com/modes/train/), and the exact model architecture printed in `training.log` and saved in the run checkpoint.
