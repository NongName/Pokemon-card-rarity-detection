"""Install the app into a Python 3.12 environment on this computer."""
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def main():
    if sys.version_info[:2] != (3, 12):
        print("Please install Python 3.12 from https://www.python.org/downloads/ and run setup again.")
        print("Detected Python:", sys.version.split()[0])
        return 1

    requirements = ROOT / "requirements.txt"
    if not requirements.is_file():
        print("requirements.txt is missing. Extract the entire ZIP before running setup.")
        return 1

    environment = ROOT / ".venv-web"
    python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not python.is_file():
        print("Creating this computer's Python environment...", flush=True)
        venv.EnvBuilder(with_pip=True).create(environment)

    print("Installing dependencies. Internet access is required; the first setup may take several minutes.", flush=True)
    subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(requirements)], check=True)
    print("Setup complete. Start the app and open http://localhost:8501")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (subprocess.CalledProcessError, OSError) as exc:
        print("Setup failed:", exc)
        print("Check the message above, your internet connection, and that Python 3.12 is installed.")
        raise SystemExit(1)
