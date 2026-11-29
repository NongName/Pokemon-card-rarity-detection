# Pokemon Detective Rarity Card

A Python / Streamlit application for detecting a Pokémon card front in an uploaded photo or live camera, correcting its perspective, and estimating its rarity. The interface is named **Detective Pokémon**.

## Download and extract

1. Open this repository and choose **Code → Download ZIP**. If the repository is private, sign in to a GitHub account that has access, or ask the owner to send you the ZIP.
2. Extract the **entire ZIP** to a normal folder. On Windows, right-click it and choose **Extract All**. Do not run the app from inside the ZIP viewer.
3. Open the extracted project folder containing `app.py`, `SETUP_WINDOWS.bat`, and `requirements.txt`.
4. Install **Python 3.12** from <https://www.python.org/downloads/>. On Windows, enable the installer option to add Python to PATH if offered.

The trained detector, reference index, and all **2,766 reference card images** are included. You do not need to retrain the model or connect to the author's Mac. The first setup needs internet access and additional disk space to download Python libraries, including PyTorch.

## Windows quick start

1. Double-click **`SETUP_WINDOWS.bat`** once. Wait for **Setup complete**; the first installation can take several minutes.
2. Double-click **`START_WINDOWS.bat`** to start the app.
3. Open **<http://localhost:8501>** in a browser on the same computer.
4. Keep the command window open while using the app. Press **Ctrl+C** to stop it.

For later sessions, double-click **`START_WINDOWS.bat`**. Run setup again if the dependency files change or you move the project folder; Python environments are specific to their location and computer.

`SETUP_WINDOWS.bat` creates a local `.venv-web` environment and installs `requirements.txt`. `START_WINDOWS.bat` uses that environment directly, so PowerShell activation is not required. **`sh run.sh` is for macOS/Linux; use the `.bat` files on Windows.**

If double-click setup fails, open Command Prompt in the extracted folder and run:

```bat
py -3.12 setup_environment.py
.venv-web\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

If `py` is unavailable, use `python setup_environment.py` with Python 3.12 installed and available on PATH.

## macOS and Linux quick start

Open Terminal in the extracted project folder. Set up once:

```sh
python3.12 setup_environment.py
```

Then start the app:

```sh
sh run.sh
```

Open **<http://localhost:8501>**. Keep Terminal open; press **Ctrl+C** to stop. After setup, use `sh run.sh` to start future sessions. This script starts the app; it does not install dependencies.

On Debian/Ubuntu, install the system packages listed in `packages.txt` if OpenCV reports missing system libraries.

## First use and troubleshooting

- Select **Dataset example**, choose a card, and click **Analyze card** for a first check. You can also upload a clear photo with all four card corners visible.
- For camera input, open the localhost address on the same computer, allow camera permission, press **START**, and click **Analyze detected card**. Camera availability and network behaviour depend on the browser and computer.
- If setup reports the wrong Python version, install Python **3.12** and rerun setup. If a partial `.venv-web` folder remains from a failed setup or another computer, rename that environment folder and run setup again.
- If port **8501** is already in use, stop the other app instance before starting another.
- If a camera is unavailable, use **Upload photo** or **Dataset example**.
- The app can run on **CPU**; an Apple GPU is used when available. A separate GPU or the author's running computer is not required.
- Local startup and processing have been checked on macOS with installed dependencies. Setup command construction is tested for Windows, macOS, and Linux; first-time installation on a real Windows/Linux computer has not been verified.

`localhost` runs on your own computer. Downloading the source and starting it does not publish a shared online website.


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
