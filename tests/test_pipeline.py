import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from tierlens.dataset import apply_labels, discover
from tierlens.images import read_image, rectify, order_corners
from tierlens.pipeline import analyze, fuse, json_result
from tierlens.reference import ReferenceIndex, build_index
from tierlens.symbols import analyze_symbols, classify_shape


def textured_card(seed):
    rng = np.random.default_rng(seed)
    card = np.full((880, 630, 3), 215, np.uint8)
    cv2.rectangle(card, (5, 5), (624, 874), (80, 90, 100), 8)
    for _ in range(100):
        x, y = rng.integers([35, 40], [590, 820])
        color = tuple(map(int, rng.integers(15, 230, 3)))
        cv2.circle(card, (int(x), int(y)), int(rng.integers(4, 24)), color, -1)
    cv2.putText(card, f"TEST CARD {seed}", (30, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (10, 10, 10), 2)
    return card


@pytest.fixture(scope="module")
def local_index(tmp_path_factory):
    root = tmp_path_factory.mktemp("references")
    cards = root / "scarlet-violet"
    cards.mkdir()
    for n in range(1, 7):
        cv2.imwrite(str(cards / f"sv1_en_{n:03d}.jpg"), textured_card(n))
    metadata = root / "metadata"
    metadata.mkdir()
    (metadata / "sv1.json").write_text(json.dumps([
        {"id": f"sv1-{n}", "name": f"Test {n}", "rarity": "Common"} for n in range(1, 7)
    ]))
    build_index(root, root / "index", metadata_dir=metadata)
    return ReferenceIndex(root / "index")


def test_photo_rectification_and_reference_match(local_index):
    card = textured_card(3)
    source = np.float32([[0, 0], [629, 0], [629, 879], [0, 879]])
    target = np.float32([[180, 95], [780, 140], [820, 1010], [130, 970]])
    homography = cv2.getPerspectiveTransform(source, target)
    canvas = cv2.warpPerspective(card, homography, (1000, 1150), borderValue=(35, 40, 45))
    result = analyze(canvas, local_index)
    assert result["geometry"]["card"] is not None
    assert result["match"]["strong"]
    assert result["match"]["record"]["card_id"] == "sv1-3"
    assert result["tier"] == "Common"
    assert result["status"] in {"Reference verified", "Branches agree"}
    json.dumps(json_result(result))


def test_upside_down_card_matches(local_index):
    query = cv2.rotate(textured_card(4), cv2.ROTATE_180)
    match = local_index.match(query)
    assert match["strong"]
    assert match["record"]["card_id"] == "sv1-4"


def test_unrelated_image_does_not_match(local_index):
    query = np.random.default_rng(42).integers(0, 255, (880, 630, 3), dtype=np.uint8)
    assert not local_index.match(query)["strong"]


def test_blank_photo_is_not_a_card():
    result = analyze(np.full((1200, 900, 3), 127, np.uint8))
    assert result["tier"] is None
    assert result["status"] == "Card not found"


def test_scan_mode_is_explicit():
    gray = np.full((880, 630, 3), 127, np.uint8)
    assert rectify(gray, "photo")["card"] is None
    assert rectify(gray, "scan")["card"] is not None
    assert analyze(gray, mode="scan")["tier"] is None


def test_weak_match_never_overrides_symbol():
    match = {"strong": False, "record": {"name": "X", "rarity": "Hyper Rare"}}
    result = fuse({"tier": "Common"}, match)
    assert result["tier"] == "Common"
    assert result["status"] == "Provisional"


def test_unsupported_and_unlabelled_reference():
    outside = {"strong": True, "record": {"name": "X", "rarity": "ACE SPEC Rare"}}
    assert fuse({"tier": "Rare"}, outside)["status"] == "Out of scope"
    outside["record"]["rarity"] = None
    assert fuse({"tier": None}, outside)["tier"] is None


def test_shape_features():
    canvas = np.zeros((100, 300), np.uint8)
    cv2.circle(canvas, (50, 50), 25, 255, -1)
    diamond = np.int32([[150, 20], [180, 50], [150, 80], [120, 50]])
    cv2.fillPoly(canvas, [diamond], 255)
    angles = np.arange(10)*np.pi/5 - np.pi/2
    radii = np.where(np.arange(10)%2 == 0, 30, 13)
    star = np.int32(np.column_stack([250+np.cos(angles)*radii, 50+np.sin(angles)*radii]))
    cv2.fillPoly(canvas, [star], 255)
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shapes = {classify_shape(c)[0] for c in contours}
    assert shapes == {"circle", "diamond", "star"}


def test_symbol_roi_validation():
    with pytest.raises(ValueError):
        analyze_symbols(textured_card(1), (.8, .9, .2, .95))


def test_loader_rejects_invalid_bytes_and_respects_exif(tmp_path):
    with pytest.raises(ValueError):
        read_image(b"this is not an image")
    image = Image.new("RGB", (100, 150), "red")
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "rotated.jpg"
    image.save(path, exif=exif)
    assert read_image(path).shape == (100, 150, 3)


def test_dataset_excludes_older_eras_and_never_invents_labels(tmp_path):
    for folder in ["scarlet-violet", "base-set"]:
        (tmp_path / folder).mkdir()
        cv2.imwrite(str(tmp_path / folder / "sv1_en_001.jpg"), textured_card(1))
    records, summary = discover(tmp_path)
    assert summary["total_images"] == 2
    assert len(records) == 1
    labelled = apply_labels(records, metadata_dir=tmp_path / "missing")
    assert labelled[0]["rarity"] is None
    assert labelled[0]["supported"] is None


def test_corner_order_does_not_duplicate_points():
    diamond = np.float32([[0, 50], [50, 0], [100, 50], [50, 100]])
    assert len(np.unique(order_corners(diamond), axis=0)) == 4


def test_evaluation_rejects_reference_scans(local_index, tmp_path):
    from tierlens.evaluation import evaluate
    image = local_index.root / local_index.records[0]["path"]
    manifest = tmp_path / "test.csv"
    manifest.write_text(f"path,tier\n{image},Common\n")
    with pytest.raises(ValueError, match="not held-out"):
        evaluate(manifest, local_index, tmp_path / "reports")


def test_evaluation_counts_undecided_as_incorrect(tmp_path):
    from tierlens.evaluation import evaluate
    image = tmp_path / "blank.png"
    cv2.imwrite(str(image), np.full((400, 300, 3), 120, np.uint8))
    manifest = tmp_path / "test.csv"
    manifest.write_text("path,tier,shape,count,color,lighting\nblank.png,Common,circle,1,black,well-lit\n")
    report = evaluate(manifest, None, tmp_path / "reports")
    assert report["n"] == 1 and report["accuracy"] == 0
    assert report["decision_coverage"] == 0
    assert report["confusion_matrix"][0][-1] == 1
    assert report["feature_accuracy"]["shape"]["accuracy"] == 0


@pytest.mark.parametrize("nested", [False, True])
def test_small_webcam_card_is_detected(nested):
    """A card occupying about 4% of the frame must not be discarded."""
    card = cv2.resize(textured_card(3), (180, 251), interpolation=cv2.INTER_AREA)
    canvas = np.full((720, 1280, 3), (35, 40, 45), np.uint8)
    x, y = 550, 350
    canvas[y:y+251, x:x+180] = card
    if nested:
        cv2.rectangle(canvas, (20, 280), (1260, 690), (190, 190, 190), 4)
    result = rectify(canvas)
    assert result["card"] is not None
    expected = np.float32([[x,y],[x+179,y],[x+179,y+250],[x,y+250]])
    found = np.float32(result["corners"])
    intersection, _ = cv2.intersectConvexConvex(expected, found)
    union = cv2.contourArea(expected) + cv2.contourArea(found) - intersection
    assert intersection / union > .85


def test_relocated_reference_dataset(local_index, tmp_path, monkeypatch):
    import shutil
    import tierlens.reference as reference
    folder = tmp_path / "index"
    folder.mkdir()
    manifest = dict(local_index.manifest)
    manifest["dataset_root"] = str(tmp_path / "old-missing-folder")
    (folder / "manifest.json").write_text(json.dumps(manifest))
    shutil.copy2(local_index.directory / manifest["arrays"], folder / manifest["arrays"])
    monkeypatch.setattr(reference, "DEFAULT_DATASET", local_index.root)
    relocated = reference.ReferenceIndex(folder)
    assert relocated.root == local_index.root
    assert relocated.image(relocated.records[0]).shape == (880, 630, 3)
