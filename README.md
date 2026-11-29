# Pokemon Detective Rarity Card

**A computer vision web app that locates Pokémon cards, corrects perspective, and identifies rarity using visual evidence and verified reference matches.**

**Stack:** Python 3.12, PyTorch, Ultralytics YOLO11n, OpenCV, NumPy, and Streamlit.

Phone photographs introduce backgrounds, tilted cards, reflections, and tiny rarity symbols. Detective Pokémon combines a custom-trained card-front detector with classical image processing and a labelled reference library. Results include an evidence status so users can distinguish a verified identity from a provisional symbol estimate or an uncertain result.

[Screenshots](#screenshots) · [My contribution](#my-contribution) · [Technical approach](#technical-approach) · [Results](#results-and-evaluation) · [Run locally](#download-and-extract)

## Overview

- **Three input workflows:** upload a photo, use the browser camera, or select a reference-card example.
- **Custom card detection:** YOLO11n fine-tuned on real card photographs, with one detection class: `card_front`.
- **Automatic preprocessing:** refine the outer corners, correct perspective, and preserve card detail for footer analysis.
- **Two evidence branches:** read the rarity symbol's shape, colour, and count; independently verify card identity with reference matching.
- **Inspectable results:** view edge maps, corrected crops, colour masks, feature correspondences, and a downloadable JSON result.
- **Portable local setup:** trained weights, the reference index, and 2,766 reference images are included; no retraining is required to run the app.

The supported rarity scope is twelve English Scarlet & Violet sets plus Chaos Rising, using eight project tiers. The detector's front-card class is broader than the rarity lookup scope. The app does not estimate prices, authenticity, or physical condition.

## Screenshots

### Automatic symbol analysis and an explained result

![Detective Pokémon showing a Common result for Bulbasaur, agreement between symbol and reference evidence, an automatically selected footer symbol, and colour masks](docs/images/symbol-analysis.png)

Recorded local-prototype example: a Bulbasaur reference image returns **Common** with agreement between the two branches. The interface exposes the selected symbol and black, gold, and silver masks. Matching ratios shown in the UI are geometric measurements, not probabilities of rarity being correct.

<details>
<summary>View the perspective-corrected card crop</summary>

![Detective Pokémon Perspective tab displaying the corrected Trevenant card crop and the crop download control](docs/images/perspective-crop.png)

Recorded local-prototype Trevenant example. The Perspective tab exposes the corrected crop for inspection and download. These screenshots illustrate application behaviour; they are not independent accuracy tests.

</details>

## My contribution

**Project owner: [Thanapat Manmak](https://github.com/NongName).** A university image-processing project combining custom model training, classical computer vision, and an interactive web application.

My contributions included:

- Defining the application scope and user workflows: photo upload, dataset examples, continuous camera detection, and click-to-analyse rarity identification.
- Supplying the card datasets and identifying the need to add Chaos Rising reference coverage.
- Testing photo and camera workflows and reporting failures such as missed cards, unreliable symbol crops, and uncertain matches.
- Directing iterations toward automatic footer selection, improved outer-corner refinement, preservation of image detail, and clearer result presentation.
- Coordinating the report, presentation materials, and packaging requirements so another computer can run the project.

The project uses the existing YOLO11n architecture and OpenCV algorithms. The model adaptation, processing workflow, evaluation, and application integration are described below so their roles can be reviewed separately.

## Technical approach

```mermaid
flowchart TD
    A["Photo upload or captured camera frame"] --> B["Custom YOLO11n card-front detector"]
    B --> C["Outer-corner refinement and perspective correction"]
    C --> D["Preserved crop: automatic footer and HSV symbol rules"]
    C --> E["630 x 880 copy: reference retrieval, ORB and RANSAC"]
    E --> F["Artwork agreement and identity verification"]
    D --> G["Evidence fusion"]
    F --> G
    G --> H["Rarity and evidence status"]
```

Already-cropped scans bypass localisation. Uploaded photos without a YOLO detection can try the classical contour fallback. Symbol rules are skipped when perspective cannot be verified.

| Stage | Implementation | Engineering purpose |
| --- | --- | --- |
| Card localisation | Fine-tuned YOLO11n; single `card_front` class | Restrict processing to the card instead of the surrounding scene |
| Geometry | Canny contours, outer-edge line fitting, corner validation, and perspective warp | Recover an upright card while avoiding inner-artwork boundaries |
| Detail preservation | Warp from original pixels; preserve up to a 2,400-pixel long side without upscaling | Retain available detail in the small rarity mark |
| Symbol analysis | Automatic lower-left footer search, HSV masks, contour shape checks, colour and count rules | Produce an interpretable rarity estimate |
| Candidate retrieval | Low-resolution spatial Lab-colour descriptor; shortlist 35 references | Reduce the cost of detailed matching |
| Identity verification | ORB descriptors, Hamming matching, RANSAC, and artwork agreement | Reject candidates supported mainly by shared borders or text |
| Final decision | Strong reference labels take priority; symbol-only estimates stay provisional | Expose evidence quality instead of forcing a label |
| Web interface | Streamlit, resource caching, and streamlit-webrtc | Continuous camera boxes with the heavier rarity lookup triggered on click |

**YOLO detects the card; it does not predict rarity.** Rarity comes from image-processing rules and verified reference labels, rather than a separately trained eight-class neural classifier.

### Training and data

The original detector was fine-tuned from COCO-pretrained YOLO11n weights using **1,036 unique real photographs** after exact-duplicate removal. Card fronts have bounding-box annotations; card backs are negative images with no boxes.

| Partition | Unique photographs | Fronts | Back-only negatives |
| --- | ---: | ---: | ---: |
| Training | 765 | 439 | 326 |
| Validation | 150 | 84 | 66 |
| Test | 121 | 70 | 51 |

Related source images and handheld card identities stay in the same partition. Augmentation is applied after splitting. Repeating selected handheld training photographs produces 880 training entries, while the number of unique training photographs remains 765.

The main run used 640-pixel input, batch size 8, AdamW with an effective learning rate of 0.002, and rotation, translation, scaling, shear, perspective, and mosaic augmentation. It completed 47 epochs; the selected checkpoint came from epoch 35.

A separate candidate was further fine-tuned with synthetic photographs derived from 122 Chaos Rising scans. It performed worse on the unchanged real-photo validation set, so the original custom detector remains active. Adding those scans to the reference library independently improved identity coverage.

Training entry points: [dataset preparation](training/yolo_card_detector/prepare_dataset.py), [main training](training/yolo_card_detector/train.py), [Chaos Rising experiment](training/yolo_card_detector/train_chaos.py), and [evaluation](training/yolo_card_detector/evaluate.py). Raw training photographs and full experiment archives are excluded from the deployment bundle.

## Results and evaluation

### Card detection

The following is a matched re-evaluation of both checkpoints on the same real-photo partitions. Validation performance selected the active checkpoint; test results were reported afterwards.

| Detector checkpoint | Validation mAP50-95 | Test mAP50-95 | Test mAP50 | Selection |
| --- | ---: | ---: | ---: | --- |
| Original custom YOLO11n | **84.98%** | **82.14%** | 99.50% | **Active** |
| Additional Chaos Rising fine-tune | 83.42% | 80.54% | 99.50% | Comparison candidate |

These are **bounding-box detection metrics**, not end-to-end rarity accuracy. mAP50-95 evaluates progressively stricter box overlap. The result supports retaining the original checkpoint under this protocol; it does not establish why the candidate performed worse.

### Processing and software checks

| Check | Recorded result | Scope |
| --- | --- | --- |
| Fixed-threshold detector check | 70/70 fronts detected; zero false boxes across 121 test images | Confidence 0.35 and IoU at least 0.50; a separate recorded detector check |
| Corner-refinement diagnostic | Corners accepted in 7/8 photos; 6 rarity decisions and 2 uncertain results | Small diagnostic set used during development |
| Reference-derived rarity check | Correct fused tier for 32/32 scans and 32/32 synthetic versions | Known reference identities; historical scan/contour workflow |
| Software verification | **50 tests passed** on the deployment copy | Processing, UI state, portable paths, and setup command construction |

The reference-derived checks do **not** demonstrate 100% accuracy on unseen phone photographs. The geometry diagnostic records algorithmic corner acceptance rather than error against independent manual corner annotations. A broad independent real-photo rarity benchmark is still needed. The detector test also has limited capture diversity, including only eight handheld photos of two held-out identities.

See the portable [evaluation summary](docs/evaluation-summary.json), [refinement and comparison notes](docs/REFINEMENT_AND_CHAOS.md), and [original detector results](training/yolo_card_detector/RESULTS.md). Historical result files retain their original snapshots; the comparison table above uses the later matched re-evaluation.

## Limitations and next steps

- Glare, blur, low resolution, occluded corners, and tiny foil marks can produce uncertain or incorrect results.
- The symbol reader assumes a supported lower-left footer layout. A verified reference may still supply rarity when that branch cannot read the mark.
- Bent cards, reliable 180-degree detection, arbitrary backgrounds, and camera performance across different networks have not been systematically evaluated.
- The library contains 2,766 labelled references; 2,738 belong to the eight supported tiers. Other indexed rarity labels are reported as out of scope.
- The next evaluation priority is a separate real-photo test set across all eight tiers, with more capture conditions and manually annotated corners. A comparison of symbol-only, reference-only, and combined decisions would measure the benefit of evidence fusion.


## Download and extract

Install **Python 3.12**, choose **Code → Download ZIP** on GitHub, and extract the entire archive. Open the extracted folder containing `app.py` and `requirements.txt`. If the repository is private, ask the owner for access or a copy of the ZIP.

The trained model and reference library are bundled. Setup downloads Python libraries, including PyTorch, so the first installation needs internet access and additional disk space. The app then runs on your computer; the author does not need to keep a computer online.

### Windows

1. Double-click **`SETUP_WINDOWS.bat`** once and wait for **Setup complete**.
2. Double-click **`START_WINDOWS.bat`**.
3. Open **<http://localhost:8501>** and keep the command window open.

For future sessions, use `START_WINDOWS.bat`. The launcher calls the local environment directly, so PowerShell activation is unnecessary. Use the `.bat` files on Windows rather than `sh run.sh`.

### macOS and Linux

From Terminal in the extracted project folder:

```sh
python3.12 setup_environment.py   # first-time setup
sh run.sh                       # launch; reuse for later sessions
```

Open **<http://localhost:8501>**. Keep Terminal open and press **Ctrl+C** to stop the app. The app supports CPU inference; an Apple GPU is used when available.

Start with **Dataset example → choose a card → Analyze card**, then try an uploaded photograph. Camera input additionally requires browser permission and a working camera.

For Python-version errors, port conflicts, environment relocation, Linux system libraries, manual commands, or cloud hosting, see the [full setup and deployment guide](docs/RUNNING.md). A fresh Windows/Linux installation has not been verified on those systems; automated setup checks validate the command construction.

## Repository contents

| Location | Purpose |
| --- | --- |
| `app.py` | Streamlit web entry point |
| `tierlens/` | Detection, crop refinement, symbol rules and reference matching |
| `models/card_front_yolo11n.pt` | Active custom card-front detector |
| `datasets/pokemon/` | Only the reference images needed by this index |
| `data/index/` | Portable reference manifest, labels and feature arrays |
| `data/metadata/` | Reference metadata |
| `static/` and `.streamlit/config.toml` | Background, font and interface theme |
| `training/` | Training scripts and methodology; original training photographs are excluded |
| `tests/` | Automated processing and interface checks |
| `docs/` | Method and local-development documentation |

Historical training documents may refer to local research folders that are not included. Runtime files use repository-relative paths. A fresh training run needs your separately supplied and annotated training photographs. Original detector training and the additional Chaos Rising experiment are separate; the original checkpoint remains active.

The public web interface omits the local CSV evaluation controls because they accept server filesystem paths. Researchers can use the evaluation module locally. This deployment copy leaves the original local research project unchanged.

## Development checks

Use the project environment: replace `python` below with `.venv-web/bin/python` on macOS/Linux or `.venv-web\Scripts\python.exe` on Windows.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

The tests cover processing and interface state; they do not measure accuracy on all possible real photos or establish live-camera network performance.

## Third-party materials

Pokémon card images, artwork, names and logos belong to their respective rights holders. This is an educational course project and is not affiliated with Pokémon. Included font license files are retained under `static/fonts/`; the FC Retrofit font is marked non-commercial. Ultralytics and other dependencies retain their own licenses. This repository does not grant ownership of third-party assets or a new license over them.
