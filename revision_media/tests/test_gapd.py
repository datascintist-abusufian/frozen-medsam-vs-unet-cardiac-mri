"""Geometry tests for gapd.py (no GPU, no data): python -m pytest revision_media/tests -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gapd import (LV, MYO, RV, all_strategies, compose_argmax, compose_gapd,  # noqa: E402
                  gapd_box_jobs, select_margin, source_masks)

H = W = 96


def disc(cy, cx, r):
    yy, xx = np.ogrid[:H, :W]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2


def phantom():
    lab = np.zeros((H, W), np.uint8)
    rv = disc(48, 28, 16) & ~disc(48, 52, 20)
    lab[rv] = RV
    lab[disc(48, 52, 18)] = MYO
    lab[disc(48, 52, 11)] = LV
    return lab


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def box_fn(mask, margin):  # same geometry as the notebook's box_with_margin, in native pixels
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    return np.array([xs.min() - margin, ys.min() - margin, xs.max() + margin, ys.max() + margin], np.float32)


def disc_model(box):
    """A box-prompted model that returns the ellipse inscribed in the box - the 'filled disc'
    behaviour the paper observed for the myocardium prompt."""
    if box is None:
        return None
    x0, y0, x1, y1 = box
    yy, xx = np.ogrid[:H, :W]
    cy, cx, ry, rx = (y0 + y1) / 2, (x0 + x1) / 2, (y1 - y0) / 2 + 1e-6, (x1 - x0) / 2 + 1e-6
    return (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1).astype(np.float32)


def test_gapd_recovers_ring_that_argmax_loses():
    lab = phantom()
    jobs = gapd_box_jobs(source_masks(lab), box_fn, [0, 4], 0)
    probs = {k: disc_model(b) for k, b in jobs.items()}
    outs = all_strategies(probs, (H, W), [0, 4])
    d_paper = dice(outs["paper_argmax"] == MYO, lab == MYO)
    d_gapd = dice(outs["gapd_m0"] == MYO, lab == MYO)
    assert d_gapd > 0.9 > d_paper
    # LV is never removed by GAPD composition
    assert dice(outs["gapd_m0"] == LV, lab == LV) > 0.95


def test_containment_and_exclusivity():
    rng = np.random.default_rng(0)
    p = {k: rng.random((H, W)).astype(np.float32) for k in ("rv", "epi", "lv")}
    out = compose_gapd(p["rv"], p["epi"], p["lv"], (H, W), cleanup=False)
    assert set(np.unique(out)) <= {0, RV, MYO, LV}
    lv, epi = p["lv"] >= 0.5, (p["epi"] >= 0.5) | (p["lv"] >= 0.5)
    assert np.array_equal(out == LV, lv)
    assert not np.any((out == RV) & epi)


def test_missing_prompts_are_handled():
    out = compose_gapd(None, None, None, (H, W))
    assert out.sum() == 0
    out = compose_argmax(None, None, None, (H, W))
    assert out.sum() == 0


def test_select_margin_ties_go_small():
    assert select_margin({0: 0.5, 10: 0.7, 20: 0.7}) == 10
