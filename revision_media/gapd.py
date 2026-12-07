"""Geometry-Aware Prompt Decomposition (GAPD) for frozen box-prompted segmentation models.

Motivation (from the paper's own diagnostics): a box drawn around the myocardium also encloses
the LV cavity, so a box-prompted model returns a filled disc rather than a ring (62-65% of the
MedSAM myocardium mask lay inside the LV cavity), and the highest-probability merge then removes
correct LV pixels. A box can only describe a filled, roughly convex region. GAPD therefore never
asks the model for the ring itself:

  1. Decompose: prompt only filled regions -- the LV blood pool (endocardial box) and the whole
     epicardial disc (box around LV u MYO, with an epicardial context margin m_epi), plus the RV.
     Both GAPD boxes are drawn around the largest connected component of the source mask, so a
     stray false-positive pixel from the segmenter cannot inflate the box (a no-op for ground
     truth on a normal slice).
  2. Compose anatomically, not by argmax:  LV = mask(LV box);  EPI = mask(EPI box) u LV;
     MYO = EPI \\ LV;  RV = mask(RV box) \\ EPI.
  3. Clean up (optional): keep the largest connected component of LV and EPI on each slice and
     fill holes in EPI, since the epicardial region is a single filled disc by definition.

m_epi is not tuned on test data: it is selected per held-out fold on that fold's development
patients only (run_acdc_prompting.py), and fixed from all 100 ACDC patients before any M&Ms
image is processed (PROTOCOL_v3.md).

This module is pure NumPy/SciPy so it can be unit-tested without a GPU (tests/test_gapd.py).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

# ACDC label convention used throughout the paper
BG, RV, MYO, LV = 0, 1, 2, 3


def _largest_cc(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    lab, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


# ---------------------------------------------------------------- prompt construction
def source_masks(label_slice: np.ndarray) -> dict:
    """Binary masks a prompt can be built from: the three structures (as the paper uses them)
    plus, for GAPD, the largest connected component of the LV ('LVg') and of the epicardial
    region LV u MYO ('EPI'). label_slice is a ground-truth or a predicted ACDC label map."""
    lab = np.asarray(label_slice)
    return {"RV": lab == RV, "MYO": lab == MYO, "LV": lab == LV,
            "LVg": _largest_cc(lab == LV), "EPI": _largest_cc((lab == LV) | (lab == MYO))}


def gapd_box_jobs(masks: dict, box_fn, epi_margins, base_margin: float) -> dict:
    """Boxes (in the model's 1024 space) needed for every strategy on one slice and one prompt
    source. box_fn(mask, margin) -> box or None is the notebook's box_with_margin, so the paper's
    oracle/cascade boxes are reproduced exactly (base_margin = 10 px)."""
    jobs = {"RV": box_fn(masks["RV"].astype(np.uint8), base_margin),
            "MYO": box_fn(masks["MYO"].astype(np.uint8), base_margin),
            "LV": box_fn(masks["LV"].astype(np.uint8), base_margin),
            "LVg": box_fn(masks["LVg"].astype(np.uint8), base_margin)}
    for m in epi_margins:
        jobs[f"EPI{m}"] = box_fn(masks["EPI"].astype(np.uint8), m)
    return jobs


# ---------------------------------------------------------------- composition strategies
def compose_argmax(p_rv, p_myo, p_lv, shape, thr=0.5) -> np.ndarray:
    """The paper's resolve_overlap: each pixel goes to the most probable structure (>= thr)."""
    stack = np.zeros((4,) + tuple(shape), np.float32)
    for code, p in ((RV, p_rv), (MYO, p_myo), (LV, p_lv)):
        if p is not None:
            stack[code] = p
    fg_max = stack[1:].max(axis=0)
    fg_arg = stack[1:].argmax(axis=0) + 1
    return np.where(fg_max >= thr, fg_arg, 0).astype(np.uint8)


def compose_hierarchy(p_rv, p_myo, p_lv, shape, thr=0.5) -> np.ndarray:
    """Anatomical precedence without new prompts: LV first, then MYO outside LV, then RV
    outside both. Isolates the effect of replacing argmax by a fixed ordering."""
    z = np.zeros(tuple(shape), bool)
    lv = p_lv >= thr if p_lv is not None else z
    myo = (p_myo >= thr if p_myo is not None else z) & ~lv
    rv = (p_rv >= thr if p_rv is not None else z) & ~lv & ~myo
    out = np.zeros(tuple(shape), np.uint8)
    out[rv] = RV
    out[myo] = MYO
    out[lv] = LV
    return out


def compose_gapd(p_rv, p_epi, p_lv, shape, thr=0.5, cleanup=True) -> np.ndarray:
    """MYO = EPI minus LV, with LV contained in EPI and RV kept outside EPI."""
    z = np.zeros(tuple(shape), bool)
    lv = p_lv >= thr if p_lv is not None else z
    epi = p_epi >= thr if p_epi is not None else z
    if cleanup:
        lv = _largest_cc(lv)
        epi = _largest_cc(epi)
    epi = epi | lv
    if cleanup:
        epi = ndi.binary_fill_holes(epi)
    myo = epi & ~lv
    rv = (p_rv >= thr if p_rv is not None else z) & ~epi
    out = np.zeros(tuple(shape), np.uint8)
    out[rv] = RV
    out[myo] = MYO
    out[lv] = LV
    return out


def all_strategies(probs: dict, shape, epi_margins, thr=0.5) -> dict:
    """probs: {'RV','MYO','LV','LVg','EPI<m>'} -> probability map or None.
    Returns {strategy_name: label map}. Strategy names:
      paper_argmax          the published pipeline (per-structure boxes, argmax merge)
      hierarchy             same three prompts, anatomical precedence instead of argmax
      gapd_raw_m<m>         epicardial decomposition + composition, no clean-up
      gapd_m<m>             full GAPD (decomposition + composition + clean-up)
    """
    out = {"paper_argmax": compose_argmax(probs["RV"], probs["MYO"], probs["LV"], shape, thr),
           "hierarchy": compose_hierarchy(probs["RV"], probs["MYO"], probs["LV"], shape, thr)}
    for m in epi_margins:
        pe = probs[f"EPI{m}"]
        out[f"gapd_raw_m{m}"] = compose_gapd(probs["RV"], pe, probs["LVg"], shape, thr, cleanup=False)
        out[f"gapd_m{m}"] = compose_gapd(probs["RV"], pe, probs["LVg"], shape, thr, cleanup=True)
    return out


def select_margin(dev_scores: dict) -> int:
    """dev_scores: {margin: mean (RV, MYO, LV) Dice on development patients}. Highest wins; ties go to the
    smaller margin (the less aggressive prompt)."""
    best = max(dev_scores.values())
    return min(m for m, v in dev_scores.items() if np.isclose(v, best, atol=1e-9))
