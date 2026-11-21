import time
import numpy as np

from .config import TIERS
from .images import rectify
from .symbols import DEFAULT_ROI, analyze_symbols, analyze_symbols_auto


def fuse(symbol: dict, match: dict | None) -> dict:
    """A weak match never overrides the symbol branch or supplies a known label."""
    record = (match or {}).get("record")
    if match and match.get("strong") and record and record.get("rarity"):
        if record["rarity"] not in TIERS:
            return dict(tier=None, status="Out of scope", source="Reference match",
                        explanation=f"Matched {record['name']}, whose rarity is {record['rarity']}; this is outside the eight project tiers.")
        agree = symbol.get("tier") == record["rarity"]
        return dict(tier=record["rarity"], status="Branches agree" if agree else "Reference verified",
                    source="Symbol + reference" if agree else "Reference match",
                    explanation="Symbol analysis and the reference label agree." if agree else
                    "Using the strong reference match. The symbol branch was uncertain or disagreed.")
    if symbol.get("tier"):
        return dict(tier=symbol["tier"], status="Provisional", source="Symbol only",
                    explanation="Symbol estimate only; card identity and supported era are not verified.")
    return dict(tier=None, status="Uncertain", source="Insufficient evidence",
                explanation="Try a sharp, evenly lit photo with all four corners visible, or adjust the symbol crop.")


def analyze(image: np.ndarray, index=None, mode="photo", roi=DEFAULT_ROI, shortlist=35,
            *, geometry=None) -> dict:
    start = time.monotonic()
    geometry = rectify(image, mode) if geometry is None else geometry
    if geometry["card"] is None:
        return dict(tier=None, status="Card not found", source="Card detection",
                    explanation="Use a contrasting background and include all four card corners. For a cropped scan, choose scan mode.",
                    geometry=geometry, symbol=None, match=None, seconds=round(time.monotonic()-start, 3))
    card = geometry["card"]
    # Analyze the independent contour-rectified image FIRST. Do not align the
    # symbol branch using the winning reference: that would confound evaluation.
    symbol_card = geometry.get("high_resolution_card", card)
    symbol = ((analyze_symbols_auto(symbol_card) if roi is None else analyze_symbols(symbol_card, roi))
              if geometry.get("perspective_verified", True) else None)
    match = index.match(card, shortlist) if index else None
    result = fuse(symbol or {}, match)
    if roi is None and result["status"] == "Uncertain":
        result["explanation"] = "Use a sharp photo with the lower-left card footer visible. Move closer and avoid glare."
    if not geometry.get("perspective_verified", True):
        result["explanation"] += (" Perspective could not be verified; symbol rules were skipped. "
                                  "Hold the card straight with all corners visible for symbol analysis.")
    result.update(geometry=geometry, symbol=symbol, match=match,
                  seconds=round(time.monotonic()-start, 3))
    return result


def json_result(result: dict) -> dict:
    """Downloadable report with arrays removed, retaining measurements/provenance."""
    def clean(obj):
        if isinstance(obj, np.ndarray):
            return None
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items() if not isinstance(v, np.ndarray)}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        if isinstance(obj, np.generic):
            return obj.item()
        return obj
    return clean(result)
