"""Reproducible smoke checks on provided scans and synthetic photos.

Run from the project root: .venv/bin/python -m tests.smoke_dataset
These examples come from the reference library, not a held-out camera dataset.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from tierlens.config import ROOT, TIERS
from tierlens.pipeline import analyze
from tierlens.reference import ReferenceIndex


def main():
    cv2.setNumThreads(2)
    index = ReferenceIndex()
    output = ROOT / "reports" / "evaluations" / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for tier in TIERS:
        records = [r for r in index.records if r["rarity"] == tier]
        # Spread examples across the ordered set collection.
        selected = [records[i] for i in np.linspace(0, len(records)-1, 4).astype(int)]
        for record in selected:
            card = index.image(record)
            for scenario in ("scan", "synthetic_photo"):
                query = card
                if scenario == "synthetic_photo":
                    src = np.float32([[0, 0], [629, 0], [629, 879], [0, 879]])
                    dst = np.float32([[180, 95], [780, 140], [820, 1010], [130, 970]])
                    # A moderate lighting shift and perspective transform.
                    lit = np.clip(card.astype(np.float32)*.82+12, 0, 255).astype(np.uint8)
                    query = cv2.warpPerspective(lit, cv2.getPerspectiveTransform(src, dst),
                                               (1000, 1150), borderValue=(35, 40, 45))
                    if record == selected[0]:
                        cv2.imwrite(str(output / (tier.lower().replace(" ", "_")+".jpg")), query)
                result = analyze(query, index, mode="scan" if scenario == "scan" else "photo")
                match = result["match"] or {}
                matched = match.get("record") or {}
                results.append(dict(scenario=scenario, expected=tier, card_id=record["card_id"],
                    predicted=result["tier"], status=result["status"],
                    symbol_tier=(result["symbol"] or {}).get("tier"),
                    matched_id=matched.get("card_id") if match.get("strong") else None,
                    seconds=result["seconds"]))
            print(tier, record["card_id"], "checked", flush=True)
    report = dict(kind="Reference-scan and synthetic-photo smoke checks; NOT held-out accuracy", results=results)
    report["summary"] = {}
    for scenario in ("scan", "synthetic_photo"):
        subset = [r for r in results if r["scenario"] == scenario]
        report["summary"][scenario] = dict(n=len(subset),
            correct_tier=sum(r["predicted"] == r["expected"] for r in subset),
            correct_identity=sum(r["matched_id"] == r["card_id"] for r in subset),
            correct_symbol=sum(r["symbol_tier"] == r["expected"] for r in subset),
            average_seconds=round(float(np.mean([r["seconds"] for r in subset])), 3))
    (output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0 if all(r["predicted"] == r["expected"] and r["matched_id"] == r["card_id"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
