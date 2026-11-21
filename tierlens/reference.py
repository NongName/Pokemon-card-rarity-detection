"""Coarse visual retrieval followed by ORB + Hamming + RANSAC verification."""
import json
import hashlib
import os
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from .config import CARD_SIZE, DEFAULT_DATASET, DEFAULT_INDEX, METADATA_DIR
from .dataset import apply_labels, discover, export_labels
from .images import read_image, resize_card

INDEX_VERSION = 1


def visual_descriptor(card):
    # Preserve coarse spatial layout; remove brightness offset in luminance.
    thumb = cv2.resize(card, (16, 22), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(thumb, cv2.COLOR_BGR2LAB).astype(np.float32) / 255
    lab[:, :, 0] -= lab[:, :, 0].mean()
    lab[:, :, 1:] -= .5
    return lab.ravel()


def orb_features(card, count=1200):
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2., (8, 8)).apply(gray)
    orb = cv2.ORB_create(nfeatures=count, scaleFactor=1.2, nlevels=8, fastThreshold=12)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 32), np.uint8)
    return np.float32([k.pt for k in keypoints]), descriptors


def build_index(dataset: Path, directory: Path = DEFAULT_INDEX, metadata_dir=METADATA_DIR,
                labels_csv=None, limit=None, progress=None) -> dict:
    start = time.monotonic()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records, summary = discover(dataset)
    records = apply_labels(records, metadata_dir, labels_csv)
    if limit:
        records = records[:limit]
    if not records:
        raise ValueError("No supported card filenames found. Select the supplied dataset folder.")
    valid, thumbnails, points, descriptors, offsets, failures = [], [], [], [], [0], []
    for i, record in enumerate(records):
        try:
            payload = (Path(dataset) / record["path"]).read_bytes()
            card = resize_card(read_image(payload))
            record["sha256"] = hashlib.sha256(payload).hexdigest()
            xy, desc = orb_features(card, count=1000)
            valid.append(record)
            thumbnails.append(visual_descriptor(card))
            points.append(xy)
            descriptors.append(desc)
            offsets.append(offsets[-1] + len(desc))
        except (ValueError, cv2.error) as exc:
            failures.append(dict(path=record["path"], error=str(exc)))
        if progress and (i % 25 == 0 or i == len(records)-1):
            progress(i+1, len(records), record["card_id"])
    if not valid:
        raise ValueError("None of the discovered images could be decoded.")
    generation = uuid.uuid4().hex[:12]
    array_name = f"features-{generation}.npz"
    np.savez_compressed(directory / array_name, thumbnails=np.array(thumbnails, np.float32),
                        points=np.concatenate(points), descriptors=np.concatenate(descriptors),
                        offsets=np.array(offsets, np.int64))
    manifest = dict(version=INDEX_VERSION, generation=generation,
                    dataset_root=str(Path(dataset).resolve()), arrays=array_name,
                    records=valid, summary=summary, failures=failures,
                    labeled_cards=sum(bool(r["rarity"]) for r in valid),
                    supported_cards=sum(r["supported"] is True for r in valid),
                    build_seconds=round(time.monotonic()-start, 2))
    temp = directory / f"manifest-{generation}.tmp"
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, directory / "manifest.json")  # readers see only a complete generation
    export_labels(valid, directory / "labels.csv")
    return manifest


class ReferenceIndex:
    def __init__(self, directory: Path = DEFAULT_INDEX):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("version") != INDEX_VERSION:
            raise ValueError("Reference index version changed; rebuild the index.")
        self.records = self.manifest["records"]
        self.root = Path(self.manifest["dataset_root"])
        if not self.root.is_absolute():
            self.root = (self.directory.resolve().parents[1] / self.root).resolve()
        # Recover when the images moved together with the project folder.
        if not self.root.is_dir():
            if DEFAULT_DATASET.is_dir():
                self.root = DEFAULT_DATASET.resolve()
                self.manifest["dataset_root"] = str(self.root)
            else:
                raise ValueError("Reference image folder is missing. Restore the dataset or rebuild the index with its new location.")
        with np.load(self.directory / self.manifest["arrays"], allow_pickle=False) as data:
            self.thumbnails = data["thumbnails"]
            self.points = data["points"]
            self.descriptors = data["descriptors"]
            self.offsets = data["offsets"]
        if len(self.thumbnails) != len(self.records) or len(self.offsets) != len(self.records)+1:
            raise ValueError("Reference index is incomplete. Rebuild it.")

    def image(self, record):
        return resize_card(read_image(self.root / record["path"]))

    def match(self, card: np.ndarray, shortlist: int = 35) -> dict:
        query_points, query_desc = orb_features(card, 1800)
        empty = dict(record=None, strong=False, reason="Not enough image detail to match.",
                     inliers=0, matches=0, inlier_ratio=0., coverage=0., candidates=[],
                     aligned=None, visualization=None, score=0.)
        if len(query_desc) < 15:
            return empty
        distances = []
        for query in (card, cv2.rotate(card, cv2.ROTATE_180)):
            d = self.thumbnails - visual_descriptor(query)
            distances.append(np.mean(d*d, axis=1))
        distance = np.minimum(*distances)
        indices = np.argsort(distance)[:min(shortlist, len(self.records))]
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        candidates = []
        for idx in indices:
            start, end = self.offsets[idx:idx+2]
            ref_desc = self.descriptors[start:end]
            ref_points = self.points[start:end]
            if len(ref_desc) < 4:
                continue
            pairs = matcher.knnMatch(query_desc, ref_desc, k=2)
            good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .72*pair[1].distance]
            # A reference keypoint may vote only once.
            unique = {}
            for m in sorted(good, key=lambda x: x.distance):
                unique.setdefault(m.trainIdx, m)
            good = list(unique.values())
            if len(good) < 8:
                continue
            src = np.float32([query_points[m.queryIdx] for m in good])
            dst = np.float32([ref_points[m.trainIdx] for m in good])
            homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4., maxIters=2000)
            if homography is None or mask is None or not np.isfinite(homography).all():
                continue
            keep = mask.ravel().astype(bool)
            inliers = int(keep.sum())
            if inliers < 4:
                continue
            coverage = cv2.contourArea(cv2.convexHull(dst[keep])) / (CARD_SIZE[0]*CARD_SIZE[1])
            # Reject degenerate/folded transforms that collapse unrelated images.
            w, h = CARD_SIZE
            boundary = np.float32([[[0, 0]], [[w-1, 0]], [[w-1, h-1]], [[0, h-1]]])
            projected = cv2.perspectiveTransform(boundary, homography)
            area = abs(cv2.contourArea(projected)) / (w*h)
            if not cv2.isContourConvex(projected) or not .35 < area < 2.5:
                continue
            if np.max(np.abs(projected)) > max(w, h)*2:
                continue
            # Shared text/energy/borders can match across unrelated cards. Demand
            # identity evidence inside the artwork, away from the frame/template.
            art = dst[keep]/np.array(CARD_SIZE)
            art = art[(art[:,0]>.12)&(art[:,0]<.88)&(art[:,1]>.23)&(art[:,1]<.57)]
            art_coverage = (cv2.contourArea(cv2.convexHull(art.astype(np.float32)))
                            if len(art)>=3 else 0.)
            ratio = inliers / len(good)
            score = inliers * (.5 + .5*ratio) * min(1., coverage/.2)
            candidates.append(dict(index=int(idx), record=self.records[idx], inliers=inliers,
                                   matches=len(good), inlier_ratio=ratio, coverage=coverage,
                                   rank_score=score, artwork_inliers=len(art), artwork_coverage=art_coverage, homography=homography, src=src[keep], dst=dst[keep]))
        if not candidates:
            return {**empty, "reason": "No geometrically verified reference match. Try a clearer photo or a larger shortlist."}
        candidates.sort(key=lambda c: c["rank_score"], reverse=True)
        best = candidates[0]
        runner_up = candidates[1]["rank_score"] if len(candidates) > 1 else 0
        separation = (best["rank_score"]-runner_up)/max(best["rank_score"], 1)
        geometric = (best["inliers"] >= 22 and best["inlier_ratio"] >= .4 and
                     best["coverage"] >= .12 and separation >= .15)
        proposed = cv2.warpPerspective(card, best["homography"], CARD_SIZE)
        artwork_similarity = 0.
        try:
            reference = self.image(best["record"])
            vectors = []
            for picture in (proposed, reference):
                h,w = picture.shape[:2]
                art = picture[round(.23*h):round(.57*h),round(.12*w):round(.88*w)]
                art = cv2.cvtColor(cv2.resize(art,(96,64)),cv2.COLOR_BGR2GRAY)
                vector = cv2.GaussianBlur(art,(5,5),0).astype(np.float32).ravel()
                vector -= vector.mean()
                vectors.append(vector)
            denominator = np.linalg.norm(vectors[0])*np.linalg.norm(vectors[1])
            if denominator > 1:
                artwork_similarity = float(np.dot(*vectors)/denominator)
        except (OSError,ValueError):
            pass
        # Blur/glare can remove artwork keypoints. Spatial image agreement can
        # still verify artwork, but generic borders and shared text cannot.
        artwork_verified = ((best["artwork_inliers"] >= 4 and best["artwork_coverage"] >= .008 and artwork_similarity >= .65) or
            (best["artwork_inliers"] >= 8 and best["artwork_coverage"] >= .02 and artwork_similarity >= .35))
        strong = bool(geometric and artwork_verified)
        aligned = proposed if strong else None
        visual = None
        if strong:
            try:
                ref = self.image(best["record"])
                visual = np.hstack([card.copy(), ref])
                for a, b in zip(best["src"][:45], best["dst"][:45]):
                    cv2.line(visual, tuple(a.astype(int)),
                             (int(b[0])+CARD_SIZE[0], int(b[1])), (100, 210, 120), 1)
            except ValueError:
                pass
        return dict(record=best["record"], strong=strong,
                    reason="Strong geometric match." if strong else "Weak or ambiguous match; reference label not accepted.",
                    inliers=best["inliers"], matches=best["matches"],
                    inlier_ratio=round(best["inlier_ratio"], 3), coverage=round(best["coverage"], 3),
                    score=round(min(1., best["inliers"]/100) * best["inlier_ratio"], 3),
                    separation=round(separation, 3), artwork_inliers=best["artwork_inliers"],
                    artwork_coverage=round(best["artwork_coverage"],4), artwork_similarity=round(artwork_similarity,3), aligned=aligned, visualization=visual,
                    candidates=[{k: c[k] for k in ("record", "inliers", "matches", "inlier_ratio", "coverage")}
                                for c in candidates[:5]])
