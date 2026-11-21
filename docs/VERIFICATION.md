# Verification

Completed during implementation on 8 November 2026.

- Python source compilation: passed.
- Dependency consistency (`pip check`): passed.
- Automated tests (`python -m pytest -q`): **14 passed**.
- Streamlit application test: initial screen and dataset-example analysis rendered without exceptions; the example returned agreeing symbol and reference branches.
- Browser check: reference count, dataset selection, scan analysis, intermediate images and symbol measurements displayed correctly. An upload was exercised. A stale imported processing module was resolved by restarting the server; the corrected uploaded JPEG was also verified through the CLI.
- The provided dataset was indexed: **2,644 labelled references**, with **2,617** within the eight tiers and **27** explicitly unsupported ACE SPEC Rare cards.

## Dataset smoke checks

The reproducible runner is `python -m tests.smoke_dataset`. Its detailed output is `reports/evaluations/smoke/verification.json`.

| Scenario | Examples | Correct card identity | Correct fused tier | Correct symbol-only tier |
|---|---:|---:|---:|---:|
| Reference scans | 32 | 32 | 32 | 28 |
| Synthetic perspective + lighting | 32 | 32 | 32 | 22 |

Examples span all eight tiers and several sets. The synthetic images are generated from reference scans. These results are **not held-out phone-photo accuracy**, and they do not establish achievement of the proposal's target. No independent camera-photo test set was supplied.

The lower symbol-only result is a material limitation. Footer crops, foil colour and symbol segmentation still require development-photo tuning. The UI exposes disagreement, uses a strong labelled reference match where available, and labels unsupported or uncertain results explicitly.

Reference matches typically took about 0.2 seconds in this small smoke run after index loading on the development machine. This is an observation, not a performance guarantee.
