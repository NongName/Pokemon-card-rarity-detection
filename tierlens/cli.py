import argparse
import json
import sys
from pathlib import Path

import cv2

from .config import DEFAULT_DATASET, DEFAULT_INDEX, METADATA_DIR
from .dataset import apply_labels, discover, export_labels, sync_metadata
from .images import read_image
from .pipeline import analyze, json_result
from .reference import ReferenceIndex, build_index


def main(argv=None):
    parser = argparse.ArgumentParser(description="TierLens classical OpenCV tools")
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("inspect", help="Summarize the local dataset")
    scan.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    sync = sub.add_parser("sync-metadata", help="Download public labels; reference images stay local")
    sync.add_argument("--directory", type=Path, default=METADATA_DIR)
    build = sub.add_parser("build-index", help="Compute visual descriptors, not ML training")
    build.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    build.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    build.add_argument("--labels", type=Path)
    build.add_argument("--metadata", type=Path, default=METADATA_DIR)
    build.add_argument("--limit", type=int)
    labels = sub.add_parser("export-labels", help="Create a CSV for manual labels")
    labels.add_argument("output", type=Path)
    labels.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    predict = sub.add_parser("predict", help="Analyze one image")
    predict.add_argument("image", type=Path)
    predict.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    predict.add_argument("--mode", choices=["photo", "scan"], default="photo")
    predict.add_argument("--output", type=Path, default=Path("reports/predictions"))
    predict.add_argument("--shortlist", type=int, default=35)
    evaluate_parser = sub.add_parser("evaluate", help="Evaluate a labelled photo CSV")
    evaluate_parser.add_argument("manifest", type=Path)
    evaluate_parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    evaluate_parser.add_argument("--output", type=Path, default=Path("reports/evaluations/evaluation"))
    evaluate_parser.add_argument("--photo-root", type=Path)
    evaluate_parser.add_argument("--mode", choices=["photo", "scan"], default="photo")
    evaluate_parser.add_argument("--allow-reference-scans", action="store_true")
    args = parser.parse_args(argv)
    cv2.setNumThreads(2)
    try:
        if args.command == "inspect":
            records, summary = discover(args.dataset)
            records = apply_labels(records)
            summary["labeled_cards"] = sum(bool(r["rarity"]) for r in records)
            print(json.dumps(summary, indent=2))
        elif args.command == "sync-metadata":
            outcomes = sync_metadata(args.directory, progress=lambda m: print(m, flush=True))
            print(json.dumps(outcomes, indent=2))
            return 1 if any(v.startswith("failed") for v in outcomes.values()) else 0
        elif args.command == "build-index":
            if args.limit is not None and args.limit < 1:
                raise ValueError("--limit must be positive")
            manifest = build_index(args.dataset, args.index, args.metadata, args.labels, args.limit,
                                   progress=lambda i, n, card: print(f"{i}/{n} {card}", flush=True))
            print(json.dumps({k: v for k, v in manifest.items() if k not in {"records", "failures"}}, indent=2))
        elif args.command == "export-labels":
            records, _ = discover(args.dataset)
            export_labels(apply_labels(records), args.output)
            print(args.output.resolve())
        elif args.command == "predict":
            index = ReferenceIndex(args.index) if (args.index / "manifest.json").exists() else None
            image = read_image(args.image)
            geometry = None
            if args.mode == "photo":
                from .card_detector import CardDetector
                from .camera_geometry import photo_geometry
                geometry = photo_geometry(image, CardDetector())
            result = analyze(image, index, mode=args.mode, roi=None, shortlist=args.shortlist, geometry=geometry)
            args.output.mkdir(parents=True, exist_ok=True)
            payload = json_result(result)
            (args.output / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            for name, image in result["geometry"].items():
                if hasattr(image, "shape"):
                    cv2.imwrite(str(args.output / f"{name}.png"), image)
            if result["symbol"]:
                cv2.imwrite(str(args.output / "symbol.png"), result["symbol"]["annotated"])
            print(json.dumps({k: payload[k] for k in ["tier", "status", "source", "explanation", "seconds"]}, indent=2))
        elif args.command == "evaluate":
            from .evaluation import evaluate
            from .card_detector import CardDetector
            detector = CardDetector()
            report = evaluate(args.manifest, ReferenceIndex(args.index), args.output,
                              args.photo_root, args.mode, args.allow_reference_scans,
                              progress=lambda i, n, status: print(f"{i}/{n} {status}", flush=True), detector=detector)
            print(json.dumps(report, indent=2))
    except (ValueError, OSError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
