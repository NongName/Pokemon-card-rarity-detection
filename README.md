# Pokemon card rarity detection

A Python / Streamlit application for detecting a Pokémon card front in an uploaded photo or live camera, correcting its perspective, and estimating its rarity. The interface is named **Detective Pokémon**.

## Run on your computer

Install **Python 3.12** and download this complete repository (GitHub **Code → Download ZIP**, then extract it). The trained model and reference library are included; running the app does not require retraining.

```sh
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell instead:
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit, normally http://localhost:8501. On Debian/Ubuntu, install the system packages listed in `packages.txt` if OpenCV reports missing system libraries.

## Deploy to Streamlit Community Cloud

1. Connect Streamlit Community Cloud to the GitHub account containing this repository. Grant access to this repository if it is private.
2. Create an app with this repository, branch **main**, and main file **app.py**.
3. Choose **Python 3.12** in Advanced settings. `requirements.txt` installs Python dependencies; `packages.txt` installs Linux dependencies.
4. Deploy and open the generated HTTPS address. Test uploads and a dataset example before testing the live camera.
5. For camera connections that cannot traverse the hosting network, configure your TURN provider credentials in **App settings → Secrets**. See `.streamlit/secrets.toml.example`. Secrets are optional for uploads and dataset examples.

Remote cameras require HTTPS, browser permission, and network connectivity. The camera uses streamlit-webrtc's default Google STUN server and can obtain TURN servers from configured Twilio or Cloudflare credentials. STUN alone is not sufficient on every network; TURN service may have its own usage costs. Never put actual credentials in Git. Continuous YOLO inference runs on the server, so CPU hosting may be slower with several simultaneous visitors.

This repository is prepared for deployment; successful local tests do not establish that a cloud deployment or camera connection has been verified.

## How it works

```text
Upload / camera → custom YOLO11n card-front detection
                → outer-corner refinement → high-resolution perspective crop
                → automatic lower-left rarity-symbol processing
                → reference retrieval + ORB / RANSAC verification
                → rarity result, provisional estimate, or uncertain
```

YOLO locates the card; it does not predict rarity. Rarity comes from image-processing rules and verified reference labels. The active custom checkpoint is `models/card_front_yolo11n.pt`. The app uses PyTorch through Ultralytics, OpenCV, NumPy and Streamlit. TensorFlow and the separate PCA/LDA midterm project are not part of this application.

The reference library contains **2,766** selected images, including Chaos Rising. Eight project rarity tiers are supported: Common, Uncommon, Rare, Double Rare, Ultra Rare, Illustration Rare, Special Illustration Rare, and Hyper Rare. Some references have out-of-scope rarities. Front-side English cards within the reference library are the intended scope. Glare, small symbols, missing references and similar artwork can produce uncertain or incorrect results.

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

```sh
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

The tests cover processing and interface state; they do not measure accuracy on all possible real photos or establish live-camera network performance.

## Third-party materials

Pokémon card images, artwork, names and logos belong to their respective rights holders. This is an educational course project and is not affiliated with Pokémon. Included font license files are retained under `static/fonts/`; the FC Retrofit font is marked non-commercial. Ultralytics and other dependencies retain their own licenses. This repository does not grant ownership of third-party assets or a new license over them.
