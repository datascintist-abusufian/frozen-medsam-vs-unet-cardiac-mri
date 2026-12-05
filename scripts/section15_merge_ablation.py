# Section 15. Merge ablation: per-structure Dice BEFORE vs AFTER the overlap-resolution step
#
# Reviewer question: is MedSAM's myocardial failure caused by box geometry on ring-shaped
# anatomy, or by the step that merges the three separately prompted masks into one label map
# (resolve_overlap: each pixel goes to the structure with the highest probability >= 0.5)?
#
# For every slice we keep each structure's OWN thresholded mask (prob >= MEDSAM_THRESHOLD,
# "pre-merge") alongside the merged label map ("post-merge", identical to the paper), and score
# both against the ground truth with the paper's own volume-Dice and patient-level averaging.
# We also record where ground-truth myocardium pixels end up, and how much of MedSAM's own
# MYO mask lies inside the ground-truth LV cavity (the "filled disk" signature of box geometry).
#
# Dataset: ACDC, the 100 officially labelled patients (001-100), ED and ES, from the Kaggle
# mirror samdazel/automated-cardiac-diagnosis-challenge-miccai17 (Section 2).
#
# HOW TO RUN (Colab, A100): run Sections 1-8 first (they only define functions and reuse the
# existing caches; they do not retrain), then this cell. It reuses the cached slices, the
# cached MedSAM embeddings, the 15 trained checkpoints in outputs/cv_v2_final/cv/ and the exact
# box constructions of the main pipeline. Exploratory and descriptive: it does not change any
# confirmatory RQ1-RQ3 result. Expected runtime: roughly 10-20 min with cached embeddings.

import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Run folder holding folds.json and fold_XX/seed_Y/unet.pt (the local runner sets these two).
CV_DIR = Path(globals().get("SECTION15_CV_DIR", ROOT / "outputs" / "cv_v2_final" / "cv"))
CASCADE_SEEDS = list(globals().get("SECTION15_SEEDS", TRAIN_SEEDS))   # [] = oracle only
FINAL_RUN_ROOT = CV_DIR.parent
TAG = str(globals().get("SECTION15_TAG", ""))   # e.g. "_with_cascade"
MERGE_TABLES = FINAL_RUN_ROOT / "tables"
MERGE_FIGURES = FINAL_RUN_ROOT / "figures_journal"
MERGE_TABLES.mkdir(parents=True, exist_ok=True)
MERGE_FIGURES.mkdir(parents=True, exist_ok=True)

with open(CV_DIR / "folds.json") as fh:
    _M_FOLDS = json.load(fh)["folds"]
_M_PATIENT_FOLD = {name: fi for fi, names in enumerate(_M_FOLDS) for name in names}
_M_MODELS = {}

assert len(cv_patients_all) == 100, "expected the 100 labelled ACDC patients"


def _m_load_unet(fold_idx: int, seed: int):
    key = (fold_idx, seed)
    if key not in _M_MODELS:
        model = build_unet()
        ckpt = CV_DIR / f"fold_{fold_idx:02d}" / f"seed_{seed}" / "unet.pt"
        state = torch.load(str(ckpt), map_location=DEVICE)
        model.load_state_dict(state["state_dict"])
        model.eval()
        _M_MODELS[key] = model
    return _M_MODELS[key]


@torch.no_grad()
def _m_unet_pred(model, img01):
    logits = model(resize_image(img01, UNET_IMG_SIZE)[None].to(DEVICE))
    up = F.interpolate(logits, size=img01.shape, mode="bilinear", align_corners=False)
    return torch.argmax(up, dim=1)[0].cpu().numpy().astype(np.uint8)


def _m_prob_stack(embed, boxes, hw):
    """Per-structure sigmoid maps, exactly as medsam_multi_condition_slice builds them."""
    H, W = hw
    stack = np.zeros((len(LABELS), H, W), dtype=np.float32)
    for s in STRUCTURES:
        if boxes.get(s) is not None:
            stack[LABELS[s]] = medsam_prob_from_box(embed, boxes[s], hw)
    return stack


def _m_dice(pred, true, eps=1e-6):
    p, t = pred.astype(bool), true.astype(bool)
    d = p.sum() + t.sum()
    return np.nan if d == 0 else 2.0 * (p & t).sum() / (d + eps)


class _VolAcc:
    """Accumulates per-phase 3D volumes for one patient and one prompting condition."""

    def __init__(self):
        self.pre = {}    # role -> structure -> list of 2D bool masks (structure's own mask)
        self.post = {}   # role -> list of merged label maps
        self.gt = {}     # role -> list of GT label maps
        self.spacing = {}
        self.px = dict(gt_myo=0, myo_kept=0, myo_to_lv=0, myo_to_rv=0, myo_to_bg=0,
                       myo_pre_hit=0, myo_pre_px=0, myo_pre_in_lvcav=0,
                       lv_pre_px=0, lv_post_px=0, overlap_px=0, fg_px=0)

    def add(self, role, prob_stack, lab, spacing):
        fg = prob_stack[1:] >= MEDSAM_THRESHOLD
        merged, overlap_px, fg_px = resolve_overlap(prob_stack)
        self.spacing[role] = tuple(spacing)
        for s in STRUCTURES:
            self.pre.setdefault(role, {}).setdefault(s, []).append(fg[LABELS[s] - 1])
        self.post.setdefault(role, []).append(merged)
        self.gt.setdefault(role, []).append(lab.astype(np.uint8))
        gm = lab == LABELS["MYO"]
        pre_myo = fg[LABELS["MYO"] - 1]
        p = self.px
        p["gt_myo"] += int(gm.sum())
        p["myo_kept"] += int((gm & (merged == LABELS["MYO"])).sum())
        p["myo_to_lv"] += int((gm & (merged == LABELS["LV"])).sum())
        p["myo_to_rv"] += int((gm & (merged == LABELS["RV"])).sum())
        p["myo_to_bg"] += int((gm & (merged == 0)).sum())
        p["myo_pre_hit"] += int((gm & pre_myo).sum())
        p["myo_pre_px"] += int(pre_myo.sum())
        p["myo_pre_in_lvcav"] += int((pre_myo & (lab == LABELS["LV"])).sum())
        p["lv_pre_px"] += int(fg[LABELS["LV"] - 1].sum())
        p["lv_post_px"] += int((merged == LABELS["LV"]).sum())
        p["overlap_px"] += overlap_px
        p["fg_px"] += fg_px

    def patient_row(self):
        """Patient-level values = mean over ED and ES of 3D volume Dice (as in the paper)."""
        out = {}
        for s in STRUCTURES:
            c = LABELS[s]
            pre_d, post_d, ring_d = [], [], []
            for role in self.post:
                gt = np.stack(self.gt[role], -1) == c
                pre = np.stack(self.pre[role][s], -1)
                post = np.stack(self.post[role], -1) == c
                pre_d.append(_m_dice(pre, gt)); post_d.append(_m_dice(post, gt))
                if s == "MYO":   # structure-aware alternative: own MYO mask minus own LV mask
                    lv_pre = np.stack(self.pre[role]["LV"], -1)
                    ring_d.append(_m_dice(pre & ~lv_pre, gt))
            out[f"{s}_dice_pre"] = float(np.nanmean(pre_d))
            out[f"{s}_dice_post"] = float(np.nanmean(post_d))
            if s == "MYO":
                out["MYO_dice_ring"] = float(np.nanmean(ring_d))
        # LV cavity volumes (mL) before/after the merge, vs ground truth
        for role in self.post:
            vml = voxel_ml(self.spacing[role])
            gt_lv = float((np.stack(self.gt[role], -1) == LABELS["LV"]).sum() * vml)
            out[f"LV_{role}_gt_ml"] = gt_lv
            out[f"LV_{role}_pre_ml"] = float(np.stack(self.pre[role]["LV"], -1).sum() * vml)
            out[f"LV_{role}_post_ml"] = float((np.stack(self.post[role], -1) == LABELS["LV"]).sum() * vml)
        out.update({f"px_{k}": v for k, v in self.px.items()})
        return out


rows = []
unet_rows = []
t0 = time.time()
for i, pdir in enumerate(cv_patients_all):
    patient = pdir.name
    data = np.load(PATHS["cache"] / f"{patient}.npz", allow_pickle=True)
    images, labels = list(data["images"]), list(data["labels"])
    metas = json.loads(str(data["metas"]))
    fold = _M_PATIENT_FOLD[patient]
    acc = {"oracle10": _VolAcc(), **{f"cascade_s{sd}": _VolAcc() for sd in CASCADE_SEEDS}}
    role_z = {}
    unet_store = {sd: {} for sd in CASCADE_SEEDS}   # seed -> role -> (preds, gts)
    for img01, lab, m in zip(images, labels, metas):
        role, H, W = m["role"], m["H"], m["W"]
        z = role_z.get(role, 0); role_z[role] = z + 1
        lab = np.asarray(lab).astype(np.uint8)
        img01 = np.asarray(img01, dtype=np.float32)
        embed = medsam_embed_slice_cached(img01, f"{patient}_{role}_{z}")   # same cache key
        gt_boxes = {s: box_with_margin((lab == LABELS[s]).astype(np.uint8), ORACLE_MARGIN_1024)
                    for s in STRUCTURES}
        acc["oracle10"].add(role, _m_prob_stack(embed, gt_boxes, (H, W)), lab, m["spacing"])
        for sd in CASCADE_SEEDS:
            up = _m_unet_pred(_m_load_unet(fold, sd), img01)
            _st = unet_store[sd].setdefault(role, ([], []))
            _st[0].append(up); _st[1].append(lab)
            c_boxes = {s: box_with_margin((up == LABELS[s]).astype(np.uint8), ORACLE_MARGIN_1024)
                       for s in STRUCTURES}
            acc[f"cascade_s{sd}"].add(role, _m_prob_stack(embed, c_boxes, (H, W)), lab, m["spacing"])
    for sd, roles in unet_store.items():
        ur = {"patient": patient, "seed": sd}
        for s_ in STRUCTURES:
            c = LABELS[s_]
            ur[f"{s_}_dice"] = float(np.nanmean([_m_dice(np.stack(p, -1) == c, np.stack(g, -1) == c)
                                                 for p, g in roles.values()]))
        unet_rows.append(ur)
    for cond, a in acc.items():
        r = a.patient_row()
        r.update({"patient": patient, "condition": cond})
        rows.append(r)
    if (i + 1) % 10 == 0:
        print(f"{i + 1}/100 patients  ({(time.time() - t0) / 60:.1f} min)")

raw = pd.DataFrame(rows)
raw.to_csv(MERGE_TABLES / f"merge_ablation_patient_by_seed{TAG}.csv", index=False)

# Seed-average the cascade per patient (as in the paper); oracle is seed-independent.
raw["method"] = np.where(raw["condition"] == "oracle10", "Oracle box", "Cascade")
num_cols = [c for c in raw.columns if c not in ("patient", "condition", "method")]
per_patient = raw.groupby(["method", "patient"], as_index=False)[num_cols].mean()
per_patient.to_csv(MERGE_TABLES / f"merge_ablation_patient{TAG}.csv", index=False)


def _boot(vals, n=2000, seed=42):
    v = np.asarray(vals, dtype=float); v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


summary = []
for method, g in per_patient.groupby("method"):
    for s in STRUCTURES:
        pre_m, pre_lo, pre_hi = _boot(g[f"{s}_dice_pre"])
        post_m, post_lo, post_hi = _boot(g[f"{s}_dice_post"])
        d_m, d_lo, d_hi = _boot(g[f"{s}_dice_post"] - g[f"{s}_dice_pre"])
        summary.append({"method": method, "structure": s,
                        "dice_pre_merge": pre_m, "pre_ci": f"[{pre_lo:.3f}, {pre_hi:.3f}]",
                        "dice_post_merge": post_m, "post_ci": f"[{post_lo:.3f}, {post_hi:.3f}]",
                        "post_minus_pre": d_m, "diff_ci": f"[{d_lo:.3f}, {d_hi:.3f}]"})
    rm, rlo, rhi = _boot(g["MYO_dice_ring"])
    summary.append({"method": method, "structure": "MYO (own MYO minus own LV)",
                    "dice_pre_merge": rm, "pre_ci": f"[{rlo:.3f}, {rhi:.3f}]",
                    "dice_post_merge": np.nan, "post_ci": "", "post_minus_pre": np.nan, "diff_ci": ""})
summary = pd.DataFrame(summary)
summary.to_csv(MERGE_TABLES / f"merge_ablation_summary{TAG}.csv", index=False)

# Pixel accounting (pooled over all patients, slices and, for the cascade, seeds)
acct = []
for method, g in raw.groupby("method"):
    p = {k[3:]: g[k].sum() for k in g.columns if k.startswith("px_")}
    acct.append({
        "method": method,
        "gt_myo_px_covered_by_own_MYO_mask": p["myo_pre_hit"] / p["gt_myo"],
        "gt_myo_px_labelled_MYO_after_merge": p["myo_kept"] / p["gt_myo"],
        "gt_myo_px_reassigned_to_LV": p["myo_to_lv"] / p["gt_myo"],
        "gt_myo_px_reassigned_to_RV": p["myo_to_rv"] / p["gt_myo"],
        "gt_myo_px_background": p["myo_to_bg"] / p["gt_myo"],
        "own_MYO_mask_inside_gt_LV_cavity": p["myo_pre_in_lvcav"] / p["myo_pre_px"],
        "LV_px_lost_in_merge": 1 - p["lv_post_px"] / p["lv_pre_px"],
        "overlap_rate": p["overlap_px"] / p["fg_px"],
    })
acct = pd.DataFrame(acct)
acct.to_csv(MERGE_TABLES / f"merge_pixel_accounting{TAG}.csv", index=False)

# LV volume before/after the merge (mL, patient mean +/- SD; bias vs ground truth)
lvv = []
for method, g in per_patient.groupby("method"):
    for role in ("ED", "ES"):
        gt = g[f"LV_{role}_gt_ml"]
        lvv.append({"method": method, "phase": role,
                    "gt_ml": gt.mean(),
                    "pre_merge_ml": g[f"LV_{role}_pre_ml"].mean(),
                    "post_merge_ml": g[f"LV_{role}_post_ml"].mean(),
                    "bias_pre_ml": (g[f"LV_{role}_pre_ml"] - gt).mean(),
                    "bias_post_ml": (g[f"LV_{role}_post_ml"] - gt).mean()})
lvv = pd.DataFrame(lvv)
lvv.to_csv(MERGE_TABLES / f"merge_lv_volumes{TAG}.csv", index=False)

pd.set_option("display.width", 200)
print("\n=== Dice before vs after merging (patient-level, 95% bootstrap CI) ===")
print(summary.round(3).to_string(index=False))
print("\n=== Where ground-truth myocardium pixels go ===")
print(acct.round(3).to_string(index=False))
print("\n=== LV volume before vs after merging (mL) ===")
print(lvv.round(1).to_string(index=False))

# Figure: paired Dice before/after merge, per method and structure
_methods = [m for m in ["Oracle box", "Cascade"] if m in set(per_patient["method"])]
fig, axes = plt.subplots(1, len(_methods), figsize=(5.5 * len(_methods), 4.2), sharey=True, squeeze=False)
axes = axes[0]
for ax, method in zip(axes, _methods):
    g = per_patient[per_patient["method"] == method]
    x = np.arange(len(STRUCTURES))
    for j, (col, lab, colr) in enumerate([("pre", "Own mask (before merge)", "#94a3b8"),
                                          ("post", "Merged label map (paper)", "#7c3aed")]):
        means, los, his = zip(*[_boot(g[f"{s}_dice_{col}"]) for s in STRUCTURES])
        ax.bar(x + (j - 0.5) * 0.38, means, 0.36, color=colr, label=lab,
               yerr=[np.array(means) - los, np.array(his) - means], capsize=3)
    rm, rlo, rhi = _boot(g["MYO_dice_ring"])
    ax.errorbar(x[1] + 0.38 * 1.05, rm, yerr=[[rm - rlo], [rhi - rm]], fmt="D", color="#0f9d58",
                label="MYO: own MYO minus own LV")
    ax.set_xticks(x); ax.set_xticklabels(STRUCTURES); ax.set_title(method)
    ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("Patient-level Dice")
axes[-1].legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(MERGE_FIGURES / f"fig_merge_ablation{TAG}.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved:", MERGE_FIGURES / f"fig_merge_ablation{TAG}.png")
print("tables:", [p.name for p in MERGE_TABLES.glob("merge_*.csv")])


# ---------------------------------------------------------------------------------------
# Reproduction check against the paper's Table (patient-level Dice, seed-averaged)
# ---------------------------------------------------------------------------------------
PAPER = {"U-Net": {"RV": 0.853, "MYO": 0.862, "LV": 0.924},
         "Cascade": {"RV": 0.856, "MYO": 0.463, "LV": 0.823},
         "Oracle box": {"RV": 0.936, "MYO": 0.486, "LV": 0.845}}
check = []
if unet_rows:
    up_ = pd.DataFrame(unet_rows).groupby("patient").mean(numeric_only=True)
    up_.to_csv(MERGE_TABLES / f"merge_unet_dice{TAG}.csv")
    for s_ in STRUCTURES:
        check.append({"method": "U-Net", "structure": s_, "this_run": up_[f"{s_}_dice"].mean(),
                      "paper": PAPER["U-Net"][s_]})
for method in ["Cascade", "Oracle box"]:
    g = per_patient[per_patient["method"] == method]
    if len(g):
        for s_ in STRUCTURES:
            check.append({"method": method + " (merged)", "structure": s_,
                          "this_run": g[f"{s_}_dice_post"].mean(), "paper": PAPER[method][s_]})
check = pd.DataFrame(check)
check["difference"] = check["this_run"] - check["paper"]
check.to_csv(MERGE_TABLES / f"merge_reproduction_check{TAG}.csv", index=False)
print("\n=== Reproduction check vs paper (patient-level Dice) ===")
print(check.round(3).to_string(index=False))
