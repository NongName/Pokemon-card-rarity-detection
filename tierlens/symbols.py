"""Heuristic symbol analysis. Scores are evidence scores, not probabilities.

The web app locates a crop automatically in the lower-left card footer.
The explicit ROI API remains available for earlier command-line experiments.
Gold/silver under glare cannot always be resolved from one photograph.
"""
import math
import cv2
import numpy as np

DEFAULT_ROI = (.240, .950, .360, 1.000)
# A search area relative to the rectified card, never to the camera frame.
# The final tight crop is selected from visible symbol components inside it.
AUTO_SEARCH_ROI = (.015, .93, .49, 1.)
TIER_RULES = {
    ("circle", 1, "black"): "Common", ("diamond", 1, "black"): "Uncommon",
    ("star", 1, "black"): "Rare", ("star", 2, "black"): "Double Rare",
    ("star", 2, "silver"): "Ultra Rare", ("star", 1, "gold"): "Illustration Rare",
    ("star", 2, "gold"): "Special Illustration Rare", ("star", 3, "gold"): "Hyper Rare",
}


def classify_shape(contour: np.ndarray) -> tuple[str, dict]:
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    circularity = 4 * math.pi * area / max(perimeter * perimeter, 1)
    solidity = area / max(hull_area, 1)
    vertices = len(cv2.approxPolyDP(contour, .045 * perimeter, True))
    # Filled five-point stars have concavities; circles and diamonds are convex.
    if .50 < solidity < .84 and .28 < circularity < .66:
        shape = "star"
    elif circularity > .83 and solidity > .9:
        shape = "circle"
    elif vertices == 4:
        shape = "diamond"
    elif circularity > .72 and solidity > .9:
        shape = "circle"
    else:
        shape = "unknown"
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    return shape, dict(circularity=round(circularity, 3), solidity=round(solidity, 3),
                      vertices=vertices, hu_moments=hu.tolist())


def analyze_symbols(card: np.ndarray, roi=DEFAULT_ROI, *, strict_color=False) -> dict:
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("Symbol crop coordinates must be ordered fractions between 0 and 1.")
    h, w = card.shape[:2]
    box = [round(x0*w), round(y0*h), round(x1*w), round(y1*h)]
    raw = card[box[1]:box[3], box[0]:box[2]]
    if min(raw.shape[:2]) < 2:
        raise ValueError("Symbol crop is too small.")
    crop = cv2.resize(raw, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    masks = {
        "black": cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 255, 92])),
        "gold": cv2.inRange(hsv, np.array([12, 100, 100]), np.array([40, 255, 255])),
        "silver": cv2.inRange(hsv, np.array([0, 0, 190]), np.array([179, 65, 255])),
    }
    hypotheses = []
    all_blobs = []
    for color, mask in masks.items():
        # RETR_LIST also finds the enclosed gold star inside its white outline;
        # the gold card background may be connected to the outer gold region.
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        blobs = []
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            # Dimensions relative to full card, not to the user-adjustable crop.
            if not (.013*w*4 <= bw <= .029*w*4 and .009*h*4 <= bh <= .023*h*4):
                continue
            if area < 35 or not .55 <= bw / max(bh, 1) <= 1.65:
                continue
            if x <= 1 or y <= 1 or x+bw >= crop.shape[1]-1 or y+bh >= crop.shape[0]-1:
                continue
            shape, features = classify_shape(contour)
            if shape == "unknown" or (color != "black" and shape != "star"):
                continue
            # A white outline around a black/gold star is not a silver star.
            filled = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(filled, [contour], -1, 255, -1)
            filled = cv2.erode(filled, np.ones((5, 5), np.uint8))
            pixels = hsv[filled > 0]
            if not len(pixels):
                continue
            gold_fraction = np.mean((pixels[:, 0] >= 12) & (pixels[:, 0] <= 40) &
                                    (pixels[:, 1] > 100) & (pixels[:, 2] > 100))
            dark_fraction = np.mean(pixels[:, 2] < 110)
            if strict_color and color == "gold" and gold_fraction < .35:
                continue
            if strict_color and color == "black" and dark_fraction < .35:
                continue
            if color == "silver" and (gold_fraction > .25 or dark_fraction > .25):
                continue
            concavities = 0
            if shape == "star":
                try:
                    defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
                    if defects is not None:
                        concavities = sum(d[3] / 256 > .06 * max(bw, bh)
                                          for d in np.asarray(defects).reshape(-1, 4))
                except cv2.error:
                    pass
            blobs.append(dict(shape=shape, color=color, bbox=[x, y, bw, bh],
                              area=area, features=features, contour=contour,
                              concavities=int(concavities)))
        # Nested contours describe the same printed symbol; count it only once.
        deduplicated = []
        for blob in sorted(blobs, key=lambda b: b["area"]):
            x, y, bw, bh = blob["bbox"]
            center = np.array([x+bw/2, y+bh/2])
            if any(np.linalg.norm(center - np.array([b["bbox"][0]+b["bbox"][2]/2,
                                                      b["bbox"][1]+b["bbox"][3]/2])) < min(bw, bh)*.45
                   for b in deduplicated):
                continue
            deduplicated.append(blob)
        blobs = deduplicated
        # Do not cherry-pick a valid count from a larger noisy group.
        blobs.sort(key=lambda b: b["bbox"][0])
        all_blobs.extend(blobs)
        if 1 <= len(blobs) <= 3 and len({b["shape"] for b in blobs}) == 1:
            shape = blobs[0]["shape"]
            tier = TIER_RULES.get((shape, len(blobs), color))
            if tier:
                areas = [b["area"] for b in blobs]
                consistency = min(areas) / max(areas)
                if consistency < .45:
                    continue
                score = .50 + .22 * consistency
                if color != "black":
                    score -= .08  # foil color from a single photo is less reliable
                hypotheses.append(dict(tier=tier, shape=shape, count=len(blobs), color=color,
                                       score=round(score, 3), blobs=blobs))
    hypotheses.sort(key=lambda v: v["score"], reverse=True)
    annotated = crop.copy()
    best = hypotheses[0] if hypotheses else None
    ambiguous = len(hypotheses) > 1 and hypotheses[0]["tier"] != hypotheses[1]["tier"]
    for blob in (best["blobs"] if best else all_blobs):
        x, y, bw, bh = blob["bbox"]
        cv2.rectangle(annotated, (x, y), (x+bw, y+bh), (0, 180, 255), 2)
    if best and not ambiguous:
        result = {k: v for k, v in best.items() if k != "blobs"}
        result["features"] = [b["features"] for b in best["blobs"]]
        result["reason"] = "Heuristic symbol estimate; verify against a reference card."
    else:
        result = dict(tier=None, shape=None, count=0, color=None, score=0., features=[],
                      reason="Conflicting color/shape candidates." if ambiguous else
                      "No consistent rarity symbol found. Adjust crop or use a sharper photo.")
    result.update(crop=crop, annotated=annotated, masks=masks, roi=box,
                  hypotheses=[{k: v for k, v in a.items() if k != "blobs"} for a in hypotheses],
                  components=[{k: b[k] for k in ("shape", "color", "bbox", "area", "concavities")}
                              for b in all_blobs])
    return result


def lower_left_footer(card: np.ndarray) -> tuple[np.ndarray, list[int]]:
    h, w = card.shape[:2]
    x0, y0, x1, y1 = AUTO_SEARCH_ROI
    box = [round(x0*w), round(y0*h), round(x1*w), round(y1*h)]
    return card[box[1]:box[3], box[0]:box[2]].copy(), box


def analyze_symbols_auto(card: np.ndarray) -> dict:
    """Find compact circle/diamond/star groups in the lower-left card footer.

    Selection uses appearance, spacing and the end of the collector-number row.
    No reference label, filename or winning reference is used to choose the crop.
    """
    searched = analyze_symbols(card, AUTO_SEARCH_ROI, strict_color=True)
    h, w = card.shape[:2]
    search = searched["roi"]
    components = [c for c in searched["components"]
                  if (c["shape"] != "star" or c["concavities"] >= 4)
                  and (search[1] + (c["bbox"][1]+c["bbox"][3]/2)/4) / h <= .98]
    # Group nearby same-colour symbols, including triangular three-star layouts.
    groups = []
    remaining = set(range(len(components)))
    while remaining:
        found = {remaining.pop()}
        pending = list(found)
        while pending:
            i = pending.pop()
            a = components[i];ax, ay, aw, ah = a["bbox"]
            for j in list(remaining):
                b = components[j];bx, by, bw, bh = b["bbox"]
                if (a["shape"], a["color"]) != (b["shape"], b["color"]):
                    continue
                distance = np.hypot(ax+aw/2-bx-bw/2, ay+ah/2-by-bh/2)
                if distance <= 2.5 * max(aw, ah, bw, bh) and min(ah,bh)/max(ah,bh) >= .65:
                    remaining.remove(j);found.add(j);pending.append(j)
        group = [components[i] for i in found]
        if (group[0]["shape"], len(group), group[0]["color"]) in TIER_RULES:
            groups.append(group)
    candidates = []
    # Prefer a compact mark followed by whitespace, rather than a character in
    # the middle of set text or collector numbers. Handle light and dark footers.
    value = cv2.cvtColor(searched["crop"], cv2.COLOR_BGR2HSV)[:, :, 2]
    ink = value < 110 if np.median(value) > 110 else value > 175
    for group in groups:
        boxes = np.array([c["bbox"] for c in group])
        x0, y0 = boxes[:, :2].min(axis=0)
        x1, y1 = (boxes[:, :2] + boxes[:, 2:]).max(axis=0)
        padding = max(8, round(w * .005 * 4))
        box = [max(search[0], int(search[0] + (x0-padding)/4)),
               max(search[1], int(search[1] + (y0-padding)/4)),
               min(search[2], int(np.ceil(search[0] + (x1+padding)/4))),
               min(search[3], int(np.ceil(search[1] + (y1+padding)/4)))]
        roi = (box[0]/w, box[1]/h, box[2]/w, box[3]/h)
        result = analyze_symbols(card, roi, strict_color=True)
        if not result["tier"]:
            continue
        start = min(ink.shape[1], int(x1)+3)
        row = ink[int(y0):int(y1), start:]
        occupied = np.flatnonzero(np.count_nonzero(row, axis=0) >= 2)
        gap = float(occupied[0]) if len(occupied) else float(row.shape[1])
        whitespace = min(1., gap / max(1., .055*w*4))
        score = (result["score"] + .4*whitespace +
                 (.15 if result["shape"] == "star" else 0) +
                 .08 * ((y0+y1)/2) / max(1, ink.shape[0]))
        candidates.append(dict(result=result, score=float(score), box=box))
    candidates.sort(key=lambda c: c["score"], reverse=True)
    # Multiple masks may propose the same printed mark; keep a single location.
    unique = []
    for candidate in candidates:
        box = np.array(candidate["box"])
        if any(np.linalg.norm((box[:2]+box[2:])/2 -
                              (np.array(c["box"][:2])+c["box"][2:])/2) < .015*w
               for c in unique):
            continue
        unique.append(candidate)
    ambiguous = (len(unique) > 1 and unique[0]["score"] - unique[1]["score"] < .08
                 and unique[0]["result"]["tier"] != unique[1]["result"]["tier"])
    if unique:
        result = unique[0]["result"]
        if ambiguous:
            result.update(tier=None, shape=None, count=0, color=None, score=0., features=[])
        result["reason"] = ("More than one symbol-like mark was found. Move closer and keep the lower-left footer clear."
                            if ambiguous else "Symbol crop selected automatically from the card's lower-left footer; verify the estimate against a reference.")
    else:
        result = searched
        result.update(tier=None, shape=None, count=0, color=None, score=0., features=[], hypotheses=[],
                      reason="No clear symbol found in the automatic lower-left crop. Move closer, hold the card straight and avoid glare.")
    preview = searched["crop"].copy()
    a, b, c, d = result["roi"]
    cv2.rectangle(preview, ((a-search[0])*4, (b-search[1])*4),
                  ((c-search[0])*4-1, (d-search[1])*4-1), (53, 230, 163), 3)
    result.update(automatic=True, search_roi=search, region_preview=preview,
                  crop_method="Automatic lower-left symbol search")
    return result
