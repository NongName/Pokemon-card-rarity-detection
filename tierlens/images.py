"""Image loading, card contours and perspective correction. BGR internally."""
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import CARD_SIZE


def read_image(source: Path | str | bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as im:
            if im.width * im.height > 30_000_000:
                raise ValueError("Image is too large; use an image below 30 megapixels.")
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or "transparency" in im.info:
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, "white")
                im = Image.alpha_composite(bg, rgba)
            rgb = np.asarray(im.convert("RGB"))
        if min(rgb.shape[:2]) < 80:
            raise ValueError("Image is too small; use at least 80 pixels on each side.")
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot read this image. Upload a valid JPG, PNG or WebP.") from exc


def resize_card(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, CARD_SIZE, interpolation=cv2.INTER_AREA)


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order cyclically, avoiding sum/difference duplicate-corner failures."""
    pts = np.asarray(points, np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))]
    pts = np.roll(pts, -np.argmin(pts.sum(axis=1)), axis=0)
    return pts


def warp_card(image: np.ndarray, points: np.ndarray, *, preserve_resolution=False) -> np.ndarray:
    pts = order_corners(points)
    width = (np.linalg.norm(pts[1]-pts[0]) + np.linalg.norm(pts[2]-pts[3])) / 2
    height = (np.linalg.norm(pts[3]-pts[0]) + np.linalg.norm(pts[2]-pts[1])) / 2
    if width > height:
        pts = np.roll(pts, -1, axis=0)
    w, h = CARD_SIZE
    if preserve_resolution:
        # Cap memory; retain native detail without inventing pixels by upsampling.
        native_width, native_height = min(width, height), max(width, height)
        h = max(32, round(min(native_height, native_width*CARD_SIZE[1]/CARD_SIZE[0], 2400)))
        w = max(23, round(h*CARD_SIZE[0]/CARD_SIZE[1]))
    target = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(pts, target), (w, h))


def rectify(image: np.ndarray, mode: str = "photo") -> dict:
    if mode not in {"photo", "scan"}:
        raise ValueError("mode must be 'photo' or 'scan'")
    scale = min(1., 1500 / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 140)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    outline = small.copy()
    if mode == "scan":
        if small.shape[1] > small.shape[0]:
            small = cv2.rotate(small, cv2.ROTATE_90_CLOCKWISE)
        return dict(card=resize_card(image if image.shape[0]>=image.shape[1] else cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)),
                    high_resolution_card=(image.copy() if image.shape[0]>=image.shape[1] else cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)),
                    outline=outline, edges=edges,
                    gray=enhanced, corners=None, method="User-specified cropped card")
    # Dark borders can vanish at the stronger Canny threshold. Keep a second,
    # lower-threshold contour pass and rank candidates from both geometrically.
    low_edges = cv2.Canny(blurred, 20, 65)
    low_closed = cv2.morphologyEx(low_edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contour_sources = []
    for binary, source_edges in ((closed, edges), (low_closed, low_edges)):
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contour_sources.extend((contour, source_edges) for contour in contours)
    candidates = []
    area_total = small.shape[0] * small.shape[1]
    for contour, source_edges in contour_sources:
        area = cv2.contourArea(contour)
        # A handheld card can occupy only a few percent of a webcam frame.
        if area < max(area_total * .015, 800):
            continue
        for epsilon in (.015, .025, .04):
            polygon = cv2.approxPolyDP(contour, epsilon * cv2.arcLength(contour, True), True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            pts = order_corners(polygon)
            sides = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)
            a, b = (sides[0]+sides[2])/2, (sides[1]+sides[3])/2
            ratio = min(a, b) / max(a, b)
            if min(a, b) >= 30 and .42 < ratio < .90:
                candidates.append((area * (1 - abs(ratio - 63/88)), pts, source_edges))
            break
    if not candidates:
        return dict(card=None, outline=outline, edges=edges, gray=enhanced,
                    corners=None, method="No reliable four-corner card outline found")
    _, points, edges = max(candidates, key=lambda item: item[0])
    cv2.polylines(outline, [points.astype(np.int32)], True, (163, 230, 53), 4)
    for i, point in enumerate(points):
        cv2.circle(outline, tuple(point.astype(int)), 6, (0, 200, 255), -1)
    high = warp_card(image, points/scale, preserve_resolution=True)
    return dict(card=resize_card(high), high_resolution_card=high, outline=outline, edges=edges,
                gray=enhanced, corners=points.tolist(), method="Contour + perspective warp")
