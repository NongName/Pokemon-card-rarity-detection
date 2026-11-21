> This document describes the original local research workspace. For this portable deployment copy, follow the root [README](../README.md). The public copy omits local CSV evaluation controls and uses remote-camera STUN/TURN defaults. No virtual environment, raw training photos, or old reports are included.

# TierLens

A Python web app for the Pokémon TCG Card Tier Detector project. Streamlit provides the interface. The Camera option uses your custom-trained YOLO11n front-card detector continuously; OpenCV provides crop refinement, perspective correction, symbol analysis and reference matching. See [LIVE_CAMERA.md](LIVE_CAMERA.md) for the live-video workflow and verification.

## Run the app

The environment and local reference index have already been prepared in this workspace:

```sh
cd "path/to/Pokemon-card-rarity-detection"
sh run.sh
```

Open <http://localhost:8501>. Three random card previews appear on each new visit or page refresh. Click a preview image to select that card as a **Dataset example**, then click **Analyze card**. The preview cards stay fixed while you interact with the app. You can also choose a card from the dataset dropdown. Use **Upload photo** for your own pictures. Select **Scan — already cropped** for the clean dataset images; use **Photo — find card corners** for a card on a background. For Camera, press START, allow browser camera access, and choose Analyze detected card when a box appears. STOP releases the camera.

Everything runs locally. Inference does not upload images or call an external API. The optional metadata download fetches public names and rarity labels; it does not send your images.

The interface uses the supplied FC Retrofit font by Fontcraft. Its non-commercial font file and the supplied license notes are bundled in `static/fonts/`. Restart Streamlit after changing static-serving configuration so the local font can load.

## Fresh installation

Use Python 3.12 or newer. The supplied environment was tested with Python 3.12.

```sh
python3 -m venv .venv-web
.venv-web/bin/python -m pip install -r requirements.txt
.venv-web/bin/python -m tierlens.cli sync-metadata
.venv-web/bin/python -m tierlens.cli build-index
sh run.sh
```

The original development `requirements.lock.txt` (not a portable install file) records the versions installed during development on this Mac. `requirements.txt` is the portable dependency list.

The default dataset is `datasets/pokemon/` relative to this project. Paths are resolved from the project location, not the terminal's working directory. To use another dataset location:

```sh
.venv-web/bin/python -m tierlens.cli build-index --dataset "/path/to/archive"
```

The app automatically loads `data/index`; library setup and rebuilding use the command-line tools above. The index stores its dataset-root location and falls back to the configured `datasets/pokemon/` folder if that location no longer exists. Keep Python environments, metadata caches and descriptor files out of version control. The original dataset is read without modification or duplication.

## Dataset coverage

The supplied archive contains **21,199 images**, spanning many eras. This project's default allowlist selects **2,766 reference cards from 12 English Scarlet & Violet sets plus Chaos Rising**:

- Scarlet & Violet, Paldea Evolved, Obsidian Flames, 151
- Paradox Rift, Temporal Forces, Twilight Masquerade, Shrouded Fable
- Stellar Crown, Surging Sparks, Journey Together, Destined Rivals
- Chaos Rising (122 cards, including Trevenant 039/086)

All selected references have cached rarity labels. **2,738** fall into the eight project tiers. **27 ACE SPEC Rare cards and one Mega Hyper Rare card** are indexed so they can be recognised and explicitly reported as **Out of scope**. Older cards, promos, energy sets and sets with additional rarity systems are excluded from this starter scope. The allowlist is in `tierlens/config.py`.

The image filenames contain set and collector-number identifiers, not rarity labels. Names and rarity labels were downloaded separately from the public [Pokémon TCG data repository](https://github.com/PokemonTCG/pokemon-tcg-data). Metadata provenance is recorded per card. The app does not claim the dataset is an official Pokémon API.

If a label source is unavailable, you can supply your own CSV:

```sh
.venv-web/bin/python -m tierlens.cli export-labels data/my-labels.csv
# Edit the rarity column using verified labels, then:
.venv-web/bin/python -m tierlens.cli build-index --labels data/my-labels.csv
```

CSV fields: `card_id,name,rarity,path`. `card_id` and `rarity` are required for import; `name` is optional. Example IDs are `sv1-1` and `sv3pt5-1`. Leave an unknown rarity blank. Unknown labels are never inferred from collector numbers, folder names or card prices.

## What the pipeline does

1. Decode and apply EXIF orientation; limit input size.
2. Both Camera and uploaded photos use the custom YOLO11n detector to restrict the card search. If an upload has no detection, a contour fallback is attempted.
3. Find outer contours or intersect long edge-line pairs, fit the straight edges outside rounded corners, and check all four sides against the detection. Warp from original image pixels, retaining native detail up to a 2,400 px long side. A separate **630 × 880 px** copy serves reference matching. Unverified boxes keep their crop but skip symbol rules. Scan mode treats the whole input as the card.
4. Crop the collector-number footer. Segment black, gold and silver candidates in HSV. Measure circularity, solidity, polygon vertices and Hu moments; classify shapes and count deduplicated contours. Use interior colour to distinguish white outlines from silver stars.
5. Compare coarse spatial colour descriptors to shortlist references. Verify candidates using ORB descriptors, Hamming matching, a ratio test, RANSAC homography and artwork evidence; shared borders/text alone cannot verify a card.
6. Require at least 22 inliers, an inlier ratio of 0.4, reference coverage of 0.12, a valid homography and separation from the runner-up before accepting a match. These are initial heuristic thresholds, not calibrated probabilities.
7. Fuse the branches. A strong labelled match wins; agreement is shown separately. Symbol-only predictions are **Provisional**, weak evidence produces **Uncertain**, and a verified unsupported rarity produces **Out of scope**.

The symbol branch is computed from the independently rectified card, before reference matching. It is not corrected using the matched reference. This makes the two branches separately evaluable. The web app automatically selects the lower-left symbol crop after Analyze; no crop coordinates are required. Rotation and matching settings remain available. The explicit ROI API remains available for older command-line experiments. Upside-down card identity can match; rotate the input in advanced controls to make the symbol branch upright too.

## Evaluate your own photos

The archive contains reference scans, not the group's required held-out phone-photo test set. Collect at least 200 separate photos spanning the eight tiers and varied lighting/backgrounds. Keep photos used to tune thresholds separate from final test photos. Keep near-duplicates and augmented versions of the same capture in the same split. A card's clean reference image can remain in the lookup library when evaluating a separate photo of that known card.

Copy `datasets/evaluation-template.csv` and replace the example paths. Required columns are `path,tier`. Optional columns are `shape,count,color,lighting,mode`. Paths are relative to the CSV directory, unless `--photo-root` is set. The template does not contain real test photos.

```sh
.venv-web/bin/python -m tierlens.cli evaluate data/test.csv \
  --photo-root "/path/to/test-photos" \
  --output reports/evaluations/final-test
```

Or upload the CSV in **Evaluate & learn**, set the photo-root folder, and run evaluation. Outputs:

- `report.json`: fused, symbol-only and reference-only accuracy; decision coverage; per-class metrics; optional shape/count/colour and lighting results.
- `predictions.csv`: per-photo outputs and failures.
- `confusion_matrix.png`: all eight tiers plus an Unknown prediction column.

Unknowns and failed analyses count as incorrect. Exact reference images and duplicate files/content are rejected by default. This check cannot detect every re-encoded or augmented duplicate; maintain the splits carefully. `--allow-reference-scans` exists only for explicitly labelled smoke checks.

## Command-line use and verification

```sh
.venv-web/bin/python -m tierlens.cli inspect
.venv-web/bin/python -m tierlens.cli predict "/path/to/photo.jpg" --mode photo
.venv-web/bin/python -m pytest -q
.venv-web/bin/python -m tests.smoke_dataset
```

Prediction writes a JSON report and intermediate PNGs to `reports/predictions`. The smoke script checks 32 reference cards across all tiers, both as clean scans and with synthetic perspective/lighting changes. Its output under `reports/evaluations/smoke` is a **software sanity check**, not measured camera-photo accuracy. Do not present its results as achieving the proposal's 75% target.

The tests cover perspective correction and identification, upside-down matching, unrelated-image rejection, invalid uploads, EXIF orientation, shape analysis, label handling, fusion, and evaluation accounting.

## Source map

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface, upload/camera/sample inputs, stage views and evaluation UI |
| `tierlens/images.py` | Image decoding, contours and perspective correction |
| `tierlens/symbols.py` | Symbol crops, HSV masks, shape/count/colour rules |
| `tierlens/reference.py` | Index building, shortlist retrieval, ORB/RANSAC matching |
| `tierlens/dataset.py` | Dataset discovery, metadata download and CSV labels |
| `tierlens/pipeline.py` | Independent branches, fusion and JSON reports |
| `tierlens/evaluation.py` | Accuracy, confusion matrix and failure reporting |
| `tierlens/cli.py` | Command-line tools |
| `tests/` | Automated tests and dataset smoke checks |

## Practical limits

This is a working project baseline, not a validated universal card scanner. Symbol colours are sensitive to glare and foil, and small footers can blur. The contour detector assumes one mostly unobstructed card on a contrasting background; a rectangular object can be mistaken for a card. Unmatched symbol-only results cannot establish the card's era. Similar artwork can produce ambiguous candidates, which the system should decline rather than force a label. Tune on development photos and report remaining failures on untouched test photos.

A CPU is sufficient for this classical pipeline. A GPU, PyTorch and YOLO are not needed. If model training later becomes a course requirement, add a detector as a separate extension and compare it against this baseline.


## Camera capture troubleshooting

Capture a photo and click **Analyze card**. Camera capture requests 1080p when supported by the browser and camera. Keep all four corners visible on a contrasting background and avoid glare. The contour detector accepts cards occupying at least 1.5% of the image, with an 800-pixel minimum contour area, and checks nested contours. Moving closer improves both symbol readability and reference matching. This improves geometric candidate detection; it does not establish real-camera accuracy or add a trained detector.

If the project folder moves, the reference index uses the default dataset location relative to the project when its originally stored absolute folder no longer exists.

## Outer corners, high-resolution crops and Chaos Rising

See [REFINEMENT_AND_CHAOS.md](REFINEMENT_AND_CHAOS.md) for the latest implementation, training protocol, preserved original model, results and limitations. The Perspective tab offers **Download card crop**. Manual symbol coordinate sliders remain removed; rarity runs only when you click Analyze.
