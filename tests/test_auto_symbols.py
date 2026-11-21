import cv2
import numpy as np
import pytest

from tierlens.symbols import analyze_symbols_auto
from tierlens.pipeline import analyze, json_result


@pytest.mark.parametrize("scale,x", [(.75, .18), (1., .30), (1.5, .43)])
def test_crop_follows_symbol_position_and_card_size(scale, x):
    w, h = round(630*scale), round(880*scale)
    card = np.full((h, w, 3), 220, np.uint8)
    center = (round(x*w), round(.96*h))
    cv2.circle(card, center, max(4, round(.009*w)), (5, 5, 5), -1, lineType=cv2.LINE_AA)
    result = analyze_symbols_auto(card)
    x0, y0, x1, y1 = result["roi"]
    assert result["automatic"] and result["tier"] == "Common"
    assert x0 < center[0] < x1 and y0 < center[1] < y1
    assert x1-x0 < .08*w  # A located mark, not a fixed left-side strip.


def test_three_star_triangle_is_not_cut_to_one_row():
    card = np.full((880, 630, 3), 220, np.uint8)
    gold = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[25, 210, 220]]]), cv2.COLOR_HSV2BGR)[0, 0])
    for cx, cy in [(204, 840), (196, 854), (213, 854)]:
        angles = np.arange(10)*np.pi/5 - np.pi/2
        radii = np.where(np.arange(10)%2 == 0, 7, 3)
        points = np.int32(np.column_stack([cx+np.cos(angles)*radii, cy+np.sin(angles)*radii]))
        cv2.fillPoly(card, [points], gold)
    result = analyze_symbols_auto(card)
    assert result["count"] == 3 and result["tier"] == "Hyper Rare"
    assert result["roi"][1] < 833 and result["roi"][3] > 860


def test_unreadable_footer_stays_uncertain_without_asking_for_coordinates():
    card = np.full((880, 630, 3), 150, np.uint8)
    result = analyze(card, mode="scan", roi=None)
    assert result["tier"] is None
    assert result["symbol"]["automatic"]
    assert "Adjust crop" not in result["symbol"]["reason"]
    assert "adjust the symbol crop" not in result["explanation"]
    # Downloadable provenance must remain serializable even with crop previews.
    import json
    json.dumps(json_result(result))
