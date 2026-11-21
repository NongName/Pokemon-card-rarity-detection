"""Verify bundled reference and model files without loading PyTorch."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    expected = json.loads((ROOT / "ASSETS.json").read_text())
    for name, digest in expected["sha256"].items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or changed asset: {name}")
    print(f"Verified {len(expected['sha256'])} bundled assets.")


if __name__ == "__main__":
    main()
