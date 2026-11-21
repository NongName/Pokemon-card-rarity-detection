# Outer corners, native-resolution crops and Chaos Rising

Updated 18 November 2026. This update changes the web app in this project folder.

## Image-processing changes

Both uploaded photos and frozen camera captures use the custom card-front YOLO detector. Its axis-aligned box restricts the search; a box is not treated as four perspective corners.

The refinement searches raw and CLAHE-enhanced Canny contours, including convex hulls. A second method finds long image line segments, pairs opposite edges, and intersects approximately perpendicular pairs. Candidate quadrilaterals must reach all four detected boundaries, remain convex, have plausible area/aspect ratio and stay clear of the crop boundary. Straight portions of contour edges are fitted with robust lines, excluding rounded corner arcs. Line-only proposals also require edge support along all four sides. Hands and background edges therefore cannot automatically establish a verified card.

Search images are reduced to at most 1,500 px for speed. Accepted corners are mapped back to original image pixels. The perspective warp reads the original image once, preserving native detail up to a 2,400 px long side without upsampling a small input. Symbol analysis reads this preserved image; ORB reference retrieval uses a separate 630 × 880 copy. The Perspective tab offers **Download card crop**.

If corners cannot be verified, keep the detected crop for reference matching and skip symbol rules. A rectangular YOLO box alone cannot justify perspective alignment. Uploaded photos with no YOLO detection retain the classical contour fallback. This is a fallback, not evidence that a neural detection occurred.

The live camera requests 1920 × 1080 frames when supported; the browser may negotiate a lower resolution. Resizing a small camera frame cannot recover missing symbol detail.

Manual symbol coordinate sliders remain removed. Camera detection is continuous; rarity analysis still starts only when the user clicks Analyze.

## Chaos Rising references versus neural training

All **122 local Chaos Rising scans** are indexed with their published names and rarity labels, including **Trevenant me4-39 / 039/086, Rare**. The complete library now has **2,766 labelled references**, of which **2,738** use the eight project tiers. The other 28 are explicitly out of scope (27 ACE SPEC Rare, one Mega Hyper Rare). The extra rarity is not silently relabelled Hyper Rare.

Metadata source: <https://raw.githubusercontent.com/PokemonTCG/pokemon-tcg-data/master/cards/en/me4.json>. It is cached locally; inference makes no metadata network requests.

Index building computes image descriptors; it is **not neural training**. Separately, `training/yolo_card_detector/train_chaos.py` fine-tunes the existing custom YOLO11n model using Chaos Rising scans projected onto synthetic backgrounds with exact full-card bounding boxes, plus the original real-photo training images. The neural model still predicts one class, **card_front**. It does not predict rarity. Rarity combines independent symbol processing with verified reference metadata.

Training groups every Chaos scan by Pokémon/card name before creating composites. Known handheld validation names (Espurr/Ferrothorn) and test names (Golbat/Deoxys) stay outside the added training data. Other same-name alternate illustrations remain in one split. The final scan split is **94 training / 13 validation / 15 test**, yielding **282 / 26 / 30 synthetic composites**. Original real-photo splits remain unchanged. Transformations include distance, rotation, perspective, brightness, mild blur and background variation. Synthetic composites do not reproduce every real reflection, sleeve, hand or camera artifact.

Fine-tune: up to 8 epochs (early stopping after 7; best epoch 2) from the original custom checkpoint, YOLO11n, 640 px, batch 8, AdamW, learning rate 0.0003, first 10 layers frozen, seed 42, Apple MPS. Compare the resulting best validation checkpoint with the original on the unchanged real-photo validation and test sets. Model selection uses validation; test results are reported afterward. The original checkpoint remains available. See `reports/chaos_finetune/training_summary.json` and `selection.json` for the actual scores and active model decision.

The new candidate is saved as `models/card_front_chaos_yolo11n.pt`. The original detector remains active because its validation localization score is higher:

| Model | Real validation mAP50–95 | Real test mAP50–95 | Test mAP50 |
| --- | ---: | ---: | ---: |
| Original (active) | 84.98% | 82.14% | 99.50% |
| Chaos Rising fine-tune (saved candidate) | 83.42% | 80.54% | 99.50% |

These are bounding-box detection metrics, not rarity classification accuracy. This fine-tune did not demonstrate an accuracy improvement. New varied real photographs are preferable to relying on more synthetic scans alone.

## Preventing template-only reference matches

Cards can share energy icons, text and borders. Those matches previously accepted Banette for a Trevenant image when Chaos Rising was absent. Reference verification now also checks spatially spread inliers inside the artwork and brightness-normalized artwork image agreement. Layout matches without artwork evidence remain weak. This does not provide OCR, authenticity checking or perfect identity recognition.

## Verification and limits

- Automated geometry, processing, camera-state and UI regressions are recorded in `reports/crop_refinement/test.log`.
- The saved 900 × 1,200 Trevenant preview matches **me4-39 / Rare** after refinement; the old Banette false positive is rejected when Chaos Rising is removed from the reference lookup.
- Seven of eight held-out handheld photographs produced verified corners with their reviewed boxes. One difficult hand-held angle remained unverified. This is a small geometry diagnostic, not a broad accuracy estimate. See `verification.json` for per-image decisions and crop sizes; uncertain results remain in the record.
- Browser verification covers upload, correct Trevenant identity/rarity, downloadable crop and prerecorded camera integration. Automated testing does not open the real webcam.
- The temporary original attachment was no longer available for re-reading; the Trevenant reproduction uses the saved preview. High-resolution preservation is additionally checked on full-size project photographs and synthetic geometry regressions. Upscaling the preview would not restore missing detail.
- Model training and indexing improve different stages. A detected card can still have unreadable symbols, glare, blur, missing corners, unsupported rarity or an ambiguous reference. New real phone photos from other rooms/cameras are needed for a representative end-to-end rarity benchmark.

## Reproduce

From this project folder:

```sh
.venv-web/bin/python training/yolo_card_detector/train_chaos.py
.venv-web/bin/python -m tierlens.cli build-index
.venv-web/bin/python -m pytest -q tests
sh run.sh
```

Training creates a separate output directory; it does not automatically overwrite the active app checkpoint. Evaluate it before changing `MODEL_PATH` in `tierlens/card_detector.py`.
