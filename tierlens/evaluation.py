"""Evaluate real held-out photos; undecided/error cases count as incorrect."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from .config import TIERS
from .images import read_image
from .pipeline import analyze


def evaluate(manifest_path: Path, index, output: Path, photo_root=None, mode="photo",
             allow_reference_scans=False, progress=None, *, detector=None) -> dict:
    manifest_path, output = Path(manifest_path), Path(output)
    with manifest_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"path", "tier"}.issubset(reader.fieldnames or []):
            raise ValueError("Evaluation CSV requires path and tier columns.")
        rows = list(reader)
    if not rows:
        raise ValueError("Evaluation CSV is empty.")
    if len(rows) > 2000:
        raise ValueError("Use at most 2,000 photos per evaluation run.")
    root = Path(photo_root).expanduser().resolve() if photo_root else manifest_path.resolve().parent
    references = {(index.root / r["path"]).resolve() for r in index.records} if index else set()
    reference_hashes = set()
    if index and not allow_reference_scans:
        for record in index.records:
            digest = record.get("sha256")
            if not digest:
                source = index.root / record["path"]
                if source.is_file():
                    digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest:
                reference_hashes.add(digest)
    paths = []
    seen = set()
    seen_hashes = set()
    for n, row in enumerate(rows, 2):
        if row["tier"] not in TIERS:
            raise ValueError(f"Row {n}: invalid tier {row['tier']!r}.")
        path = (root / row["path"]).resolve()
        if path in seen:
            raise ValueError(f"Duplicate evaluation image: {path}")
        seen.add(path)
        if path in references and not allow_reference_scans:
            raise ValueError("Reference scans are not held-out test photos. Use your own photos; use --allow-reference-scans only for an explicitly labelled smoke test.")
        if not path.is_file():
            raise ValueError(f"Missing evaluation photo: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            raise ValueError(f"Duplicate evaluation image content: {path}")
        seen_hashes.add(digest)
        if digest in reference_hashes:
            raise ValueError("A test image is an exact copy of a reference scan, not a held-out photo.")
        if row.get("count") and row["count"] not in {"1", "2", "3"}:
            raise ValueError(f"Row {n}: count must be 1, 2 or 3.")
        if row.get("shape") and row["shape"] not in {"circle", "diamond", "star"}:
            raise ValueError(f"Row {n}: invalid shape.")
        if row.get("color") and row["color"] not in {"black", "silver", "gold"}:
            raise ValueError(f"Row {n}: invalid color.")
        paths.append(path)
    results = []
    feature_scores = defaultdict(list)
    lighting = defaultdict(list)
    for i, (row, path) in enumerate(zip(rows, paths)):
        try:
            image = read_image(path)
            input_mode = row.get("mode") or mode
            geometry = None
            if detector is not None and input_mode == "photo":
                from .camera_geometry import photo_geometry
                geometry = photo_geometry(image, detector)
            result = analyze(image, index, mode=input_mode, roi=None, geometry=geometry)
            symbol = result["symbol"] or {}
            match = result["match"] or {}
            record = match.get("record") or {}
            prediction = result["tier"] or "Unknown"
            item = dict(path=row["path"], expected=row["tier"], predicted=prediction,
                        status=result["status"], symbol_tier=symbol.get("tier") or "Unknown",
                        reference_tier=record.get("rarity") if match.get("strong") else "Unknown",
                        matched_card=record.get("card_id") if match.get("strong") else "",
                        seconds=result["seconds"], error="")
        except Exception as exc:
            # A failed image remains in the denominator and in predictions.csv.
            item = dict(path=row["path"], expected=row["tier"], predicted="Unknown", status="Error",
                        symbol_tier="Unknown", reference_tier="Unknown", matched_card="",
                        seconds=0., error=str(exc))
            symbol = {}
        for field in ("shape", "count", "color"):
            if row.get(field):
                feature_scores[field].append(str(symbol.get(field)) == row[field])
        lighting[row.get("lighting") or "unspecified"].append(item["predicted"] == row["tier"])
        results.append(item)
        if progress:
            progress(i+1, len(rows), item["status"])
    truth = [r["expected"] for r in results]
    predicted = [r["predicted"] for r in results]
    labels = [*TIERS, "Unknown"]
    predicted = [v if v in TIERS else "Unknown" for v in predicted]
    matrix = confusion_matrix(truth, predicted, labels=labels)
    report = dict(
        evaluation_kind="Reference scan smoke test (NOT held-out accuracy)" if allow_reference_scans else "Photo evaluation",
        pipeline="YOLO outer-edge refinement + native crop + automatic symbol" if detector is not None else "Contour/scan + native crop + automatic symbol",
        n=len(rows), accuracy=float(accuracy_score(truth, predicted)),
        symbol_accuracy=float(accuracy_score(truth, [r["symbol_tier"] for r in results])),
        reference_accuracy=float(accuracy_score(truth, [r["reference_tier"] or "Unknown" for r in results])),
        decision_coverage=sum(p != "Unknown" for p in predicted)/len(rows),
        average_seconds=float(np.mean([r["seconds"] for r in results])),
        labels=labels, confusion_matrix=matrix.tolist(),
        tier_counts=dict(Counter(truth)),
        feature_accuracy={k: {"accuracy": float(np.mean(v)), "n": len(v)} for k, v in feature_scores.items()},
        lighting_accuracy={k: {"accuracy": float(np.mean(v)), "n": len(v)} for k, v in lighting.items()},
        classification_report=classification_report(truth, predicted, labels=list(TIERS), output_dict=True, zero_division=0),
        errors=sum(bool(r["error"]) for r in results),
        notes="Unknown and failed predictions count as incorrect. Inspect provisional decisions separately. Reference scans and synthetic distortions do not establish phone-photo accuracy.",
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    # Lazy import keeps matplotlib/font cache work out of normal app startup.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, xticks_rotation=65, colorbar=False, cmap="Greens")
    ax.set_title(report["evaluation_kind"])
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    return report
