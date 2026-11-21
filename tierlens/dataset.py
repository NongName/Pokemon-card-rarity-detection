"""Dataset discovery and optional metadata import; never guess rarity from ID."""
import csv
import json
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from .config import IMAGE_EXTENSIONS, METADATA_DIR, SETS, TIERS

METADATA_URL = "https://raw.githubusercontent.com/PokemonTCG/pokemon-tcg-data/master/cards/en/{set_id}.json"


def discover(dataset: Path) -> tuple[list[dict], dict]:
    dataset = Path(dataset).expanduser().resolve()
    if not dataset.is_dir():
        raise ValueError(f"Dataset folder does not exist: {dataset}")
    records, excluded = [], Counter()
    seen = set()
    total = 0
    for path in sorted(dataset.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
            continue
        total += 1
        set_slug = next((p.name for p in path.parents if p.name in SETS), None)
        match = re.search(r"_en_(\d+)", path.stem, re.IGNORECASE)
        if not set_slug or not match:
            excluded[path.parent.name] += 1
            continue
        number = str(int(match.group(1)))
        card_id = f"{SETS[set_slug]}-{number}"
        if card_id in seen:
            excluded["duplicate_card_id"] += 1
            continue
        seen.add(card_id)
        records.append(dict(card_id=card_id, number=number, set_id=SETS[set_slug],
                            set_name=set_slug.replace("-", " ").title(),
                            path=path.relative_to(dataset).as_posix(), name=card_id,
                            rarity=None, label_source=None))
    return records, dict(total_images=total, selected_cards=len(records),
                         excluded_images=total-len(records), excluded_by_folder=dict(excluded))


def sync_metadata(directory: Path = METADATA_DIR, set_ids=None, progress=None) -> dict:
    """Explicit network step. Existing cache is reused; no network at inference."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    outcomes = {}
    for set_id in (set_ids or SETS.values()):
        if set_id not in SETS.values():
            raise ValueError(f"Unknown set: {set_id}")
        target = directory / f"{set_id}.json"
        if target.exists():
            outcomes[set_id] = "cached"
            continue
        try:
            req = urllib.request.Request(METADATA_URL.format(set_id=set_id),
                                         headers={"User-Agent": "TierLens-course-project/1.0"})
            with urllib.request.urlopen(req, timeout=30) as response:
                payload = response.read(12_000_001)
            if len(payload) > 12_000_000:
                raise ValueError("Metadata response too large")
            cards = json.loads(payload)
            if not isinstance(cards, list) or not all(isinstance(c, dict) and "id" in c for c in cards):
                raise ValueError("Unexpected metadata format")
            target.write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
            outcomes[set_id] = f"downloaded {len(cards)} labels"
        except (OSError, ValueError, urllib.error.URLError) as exc:
            outcomes[set_id] = f"failed: {exc}"
        if progress:
            progress(f"{set_id}: {outcomes[set_id]}")
    return outcomes


def apply_labels(records: list[dict], metadata_dir: Path = METADATA_DIR,
                 labels_csv: Path | None = None) -> list[dict]:
    labels = {}
    for path in sorted(Path(metadata_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ValueError(f"Invalid metadata cache: {path}") from exc
        if not isinstance(data, list):
            raise ValueError(f"Expected a card list in {path}")
        for card in data:
            if isinstance(card, dict) and card.get("id"):
                labels[card["id"]] = dict(name=card.get("name"), rarity=card.get("rarity"),
                    label_source=METADATA_URL.format(set_id=path.stem))
    if labels_csv:
        with Path(labels_csv).open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"card_id", "rarity"}.issubset(reader.fieldnames or []):
                raise ValueError("Labels CSV must have card_id and rarity columns.")
            used = set()
            for row in reader:
                card_id = row["card_id"].strip()
                rarity = row["rarity"].strip()
                if not rarity:
                    continue
                if not card_id or card_id in used:
                    raise ValueError(f"Missing or duplicated card_id: {card_id}")
                used.add(card_id)
                labels[card_id] = dict(name=row.get("name") or card_id, rarity=rarity,
                                      label_source="User-supplied CSV: " + Path(labels_csv).name)
    result = []
    for record in records:
        entry = dict(record)
        if record["card_id"] in labels:
            entry.update({k: v for k, v in labels[record["card_id"]].items() if v is not None})
        entry["supported"] = entry["rarity"] in TIERS if entry["rarity"] else None
        result.append(entry)
    return result


def export_labels(records: list[dict], path: Path):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["card_id", "name", "rarity", "path"])
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in writer.fieldnames} for row in records)
