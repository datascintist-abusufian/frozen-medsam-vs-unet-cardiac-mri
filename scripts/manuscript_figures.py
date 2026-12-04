# Section 15. Manuscript figures and tables not produced by Sections 1-14
# (1) Figure 1: pipeline overview built from real inputs and model outputs
# (2) Figure 3.8: construction of the oracle, cascade and perturbed box prompts
# (3) Patient-level Dice heatmaps by diagnostic group and by cardiac phase
# (4) Forest plot of the nine confirmatory tests (RQ1-RQ3) with Holm-adjusted p-values
# (5) Table 3.1: cohort summary, recomputed from the ACDC files
# (6) Check that the committed patient-level split (splits/) is the split the run used
#
# Runs after Sections 1-14 on the completed full run, in the same session. It reuses the
# cached slices and MedSAM embeddings, the trained fold/seed checkpoints, the box
# constructions of the main pipeline and the tables written by Sections 10-11, so every
# number in these figures comes from the run rather than being typed in. Nothing here
# changes a confirmatory result.

import json
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

FINAL_RUN_ROOT = ROOT / "outputs" / "cv_v2_final"
MANUSCRIPT_FIGURES = FINAL_RUN_ROOT / "figures_manuscript"
MANUSCRIPT_FIGURES.mkdir(parents=True, exist_ok=True)
MANUSCRIPT_TABLES = FINAL_RUN_ROOT / "tables"
MANUSCRIPT_TABLES.mkdir(parents=True, exist_ok=True)

_summary = pd.read_csv(MANUSCRIPT_TABLES / "summary.csv")
_confirm = pd.read_csv(MANUSCRIPT_TABLES / "confirmatory_tests.csv")
_diag = pd.read_csv(MANUSCRIPT_TABLES / "per_diagnosis.csv")
_phase = pd.read_csv(MANUSCRIPT_TABLES / "ed_es_summary.csv")

STRUCT_BOX_COLORS = {"RV": "#1f77b4", "MYO": "#d62728", "LV": "#2ca02c"}
GROUP_ORDER = ["DCM", "HCM", "MINF", "NOR", "RV"]
GROUP_LABELS = {"DCM": "DCM", "HCM": "HCM", "MINF": "MINF", "NOR": "NOR", "RV": "ARV"}


def summary_dice(method: str, structure: str) -> float:
    row = _summary[(_summary["method"] == method) & (_summary["structure"] == structure)]
    return float(row["dice_mean"].iloc[0])


def holm_adjusted(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (the adjusted values behind holm_reject)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


_confirm["p_holm"] = np.nan
for _fam, _sub in _confirm.groupby("family"):
    _confirm.loc[_sub.index, "p_holm"] = holm_adjusted(_sub["p_raw"].to_numpy())
_confirm.to_csv(MANUSCRIPT_TABLES / "confirmatory_tests_holm_adjusted.csv", index=False)


def mid_slice(patient: str, role: str = "ED"):
    """Mid-ventricular slice: the heart-containing slice closest to relative position 0.5."""
    items = load_patient_slices(patient)[role]
    pos = slice_positions([lab for _, lab in items])
    z = min(pos, key=lambda zz: abs(pos[zz] - 0.5))
    img01, lab = items[z]
    return z, img01, lab


def heart_crop(*masks, pad_frac=0.35, extra=8):
    union = np.argwhere(sum((m > 0) for m in masks))
    H, W = masks[0].shape
    if not len(union):
        return 0, 0, H, W
    (y0, x0), (y1, x1) = union.min(0), union.max(0)
    pad = int(pad_frac * max(y1 - y0, x1 - x0)) + extra
    return max(0, y0 - pad), max(0, x0 - pad), min(H, y1 + pad), min(W, x1 + pad)


def box_to_pixels(box_1024, shape):
    """MedSAM boxes live in 1024 x 1024 space; map one back onto the native slice grid."""
    H, W = shape
    x0, y0, x1, y1 = box_1024
    return x0 * W / MEDSAM_IMG_SIZE, y0 * H / MEDSAM_IMG_SIZE, x1 * W / MEDSAM_IMG_SIZE, y1 * H / MEDSAM_IMG_SIZE


def draw_box(ax, box_1024, shape, crop, color, linestyle="-", lw=2.0, label=None):
    if box_1024 is None:
        return
    x0, y0, x1, y1 = box_to_pixels(box_1024, shape)
    cy0, cx0 = crop[0], crop[1]
    ax.add_patch(Rectangle((x0 - cx0, y0 - cy0), x1 - x0, y1 - y0, fill=False,
                           edgecolor=color, linestyle=linestyle, linewidth=lw, label=label))


def show_slice(ax, img01, crop, overlay=None, title=None):
    y0, x0, y1, x1 = crop
    ax.imshow(img01[y0:y1, x0:x1], cmap="gray")
    if overlay is not None:
        ax.imshow(overlay[y0:y1, x0:x1], cmap=OVERLAY_CMAP, vmin=0, vmax=3, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


def slice_dice(pred, lab):
    return {s: binary_dice(pred == LABELS[s], lab == LABELS[s]) for s in STRUCTURES
            if (lab == LABELS[s]).any()}


def myo_boxes(patient: str, role: str, z: int, img01, lab, seed: int):
    """Oracle, cascade and perturbed (draw 0) myocardium boxes, built exactly as in Section 8."""
    gt_myo = (lab == LABELS["MYO"]).astype(np.uint8)
    unet_pred = unet_slice_pred(load_fold_seed_unet(_PATIENT_FOLD[patient], seed), img01)
    rng = random.Random(sha256_seed(patient, role, "MYO", z, 0, "perturb"))
    return {"oracle": box_with_margin(gt_myo, ORACLE_MARGIN_1024),
            "cascade": box_with_margin((unet_pred == LABELS["MYO"]).astype(np.uint8), ORACLE_MARGIN_1024),
            "perturbed": box_perturbed(gt_myo, rng)}


# ---------------------------------------------------------------------------------------
# (6) Committed split versus the split the run used
# ---------------------------------------------------------------------------------------
_committed_split = ROOT / "splits" / "acdc_5fold_seed4200.json"
_run_split = FINAL_RUN_ROOT / "cv" / "folds.json"
if _committed_split.exists() and _run_split.exists():
    _a = json.loads(_committed_split.read_text())
    _b = json.loads(_run_split.read_text())
    assert _a["fold_seed"] == _b["fold_seed"] and _a["folds"] == _b["folds"], (
        "splits/acdc_5fold_seed4200.json differs from the run's folds.json: replace the committed "
        "file with the run's folds.json so the published split is the one actually used")
    print("Committed split matches the run's folds.json (fold seed", _a["fold_seed"], ")")
else:
    print("Split check skipped (committed or run split file not found)")

# ---------------------------------------------------------------------------------------
# (5) Table 3.1: cohort summary, recomputed from the ACDC files
# ---------------------------------------------------------------------------------------
_shapes, _inplane_mm, _through_mm, _label_values, _n_files = [], [], [], set(), 0
_groups = {}
for pdir in cv_patients_all:
    info = parse_info_cfg(pdir)
    _groups[pdir.name] = info.get("Group", "UNKNOWN")
    for role in ("ED", "ES"):
        img_p, gt_p = frame_paths(pdir, int(float(info[role])))
        _n_files += int(img_p.exists()) + int(gt_p.exists())
        hdr = nib.load(str(img_p))
        sx, sy, sz = (float(v) for v in hdr.header.get_zooms()[:3])
        _shapes.extend(hdr.shape[:2]); _inplane_mm.extend([sx, sy]); _through_mm.append(sz)
        _label_values.update(np.unique(np.asarray(nib.load(str(gt_p)).dataobj)).astype(int).tolist())
_group_counts = pd.Series(_groups).value_counts()
_folds_used = json.loads(_run_split.read_text())["folds"] if _run_split.exists() else None
cohort_rows = [
    ("Patients used", f"{len(cv_patients_all)} ({cv_patients_all[0].name[-3:]}-{cv_patients_all[-1].name[-3:]})"
     + (f", {len(_folds_used)} patient-level CV folds of {len(_folds_used[0])}" if _folds_used else "")),
    ("Diagnostic groups", ", ".join(f"{g} {int(_group_counts.get(g, 0))}" for g in GROUP_ORDER)),
    ("Cardiac phases annotated", "ED, ES"),
    ("In-plane size (pixels per axis)", f"{min(_shapes)}-{max(_shapes)}"),
    ("In-plane resolution (mm per pixel)", f"{min(_inplane_mm):.2f}-{max(_inplane_mm):.2f}"),
    ("Through-plane spacing (mm)", f"{min(_through_mm):.1f}-{max(_through_mm):.1f}"),
    ("Label values present", ", ".join(str(v) for v in sorted(_label_values))),
    ("ED/ES image and mask files hashed", str(_n_files)),
]
cohort_df = pd.DataFrame(cohort_rows, columns=["property", "value"])
cohort_df.to_csv(MANUSCRIPT_TABLES / "cohort_summary.csv", index=False)
print(cohort_df.to_string(index=False))

# ---------------------------------------------------------------------------------------
# (4) Forest plot of the nine confirmatory tests
# ---------------------------------------------------------------------------------------
_fam_titles = {"RQ1": "RQ1  U-Net Dice minus 0.85 target",
               "RQ2": "RQ2  cascade minus U-Net",
               "RQ3": "RQ3  perturbed minus oracle box"}
_fam_colors = {"RQ1": "#1f6feb", "RQ2": "#d97706", "RQ3": "#7c3aed"}
_rows_plot = []
for fam in ["RQ1", "RQ2", "RQ3"]:
    sub = _confirm[_confirm["family"] == fam].set_index("structure").reindex(STRUCTURES)
    shift = RQ1_DICE_TARGET if fam == "RQ1" else 0.0
    for s, r in sub.iterrows():
        _rows_plot.append({"family": fam, "structure": s, "est": r["statistic"] - shift,
                           "lo": r["ci_lo"] - shift, "hi": r["ci_hi"] - shift,
                           "p_holm": r["p_holm"], "verdict": r.get("verdict", "")})
_fp = pd.DataFrame(_rows_plot)

fig, ax = plt.subplots(figsize=(10, 5.6))
y_pos, y = [], 0
for fam in ["RQ1", "RQ2", "RQ3"]:
    for _, r in _fp[_fp["family"] == fam].iterrows():
        ax.errorbar(r["est"], -y, xerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]], fmt="o",
                    color=_fam_colors[fam], capsize=4, markersize=6)
        p_txt = "<0.001" if r["p_holm"] < 0.001 else f"{r['p_holm']:.3f}"
        ax.text(1.02, -y, f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]   p_Holm {p_txt}   {r['verdict']}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8.5)
        y_pos.append((-y, f"{fam}  {r['structure']}"))
        y += 1
    y += 0.6
ax.axvline(0, color="black", linewidth=1)
ax.set_yticks([p for p, _ in y_pos]); ax.set_yticklabels([lab for _, lab in y_pos])
ax.set_xlabel("Patient-level Dice difference (mean, 95% bootstrap CI; n = 100)")
ax.grid(axis="x", alpha=0.3)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", color=_fam_colors[f], linestyle="", label=_fam_titles[f])
                   for f in ["RQ1", "RQ2", "RQ3"]], loc="lower left", fontsize=8.5)
fig.tight_layout()
fig.savefig(MANUSCRIPT_FIGURES / "fig_forest_confirmatory.png", dpi=300, bbox_inches="tight")
plt.show()

# ---------------------------------------------------------------------------------------
# (3) Patient-level Dice heatmaps: (a) by diagnostic group, (b) by cardiac phase
# ---------------------------------------------------------------------------------------
_hm_methods = [("U-Net", "U-Net"), ("UNet->MedSAM cascade", "Cascade"), ("oracle10", "Oracle box")]
_cols_a = [(m, s) for m, _ in _hm_methods for s in STRUCTURES]
mat_a = np.array([[_diag[(_diag["method"] == m) & (_diag["structure"] == s) & (_diag["group"] == g)]["dice_mean"].mean()
                   for (m, s) in _cols_a] for g in GROUP_ORDER])
_cols_b = [(m, s) for m, _ in _hm_methods[:2] for s in STRUCTURES]
mat_b = np.array([[_phase[(_phase["method"] == m) & (_phase["structure"] == s) & (_phase["role"] == role)]["dice_mean"].mean()
                   for (m, s) in _cols_b] for role in ("ED", "ES")])
pd.DataFrame(mat_a, index=[GROUP_LABELS[g] for g in GROUP_ORDER],
             columns=[f"{m}|{s}" for m, s in _cols_a]).to_csv(MANUSCRIPT_TABLES / "heatmap_by_group.csv")
pd.DataFrame(mat_b, index=["ED", "ES"],
             columns=[f"{m}|{s}" for m, s in _cols_b]).to_csv(MANUSCRIPT_TABLES / "heatmap_by_phase.csv")

_short = dict(_hm_methods)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [9, 6]})
for ax, mat, cols, rows, title in [
        (axes[0], mat_a, _cols_a, [GROUP_LABELS[g] for g in GROUP_ORDER], "(a) By diagnostic group (n = 20 each)"),
        (axes[1], mat_b, _cols_b, ["ED", "ES"], "(b) By cardiac phase (n = 100)")]:
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="black" if mat[i, j] > 0.6 else "white")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"{_short[m]}\n{s}" for m, s in cols], fontsize=8.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    for k in range(1, len(cols) // len(STRUCTURES)):
        ax.axvline(k * len(STRUCTURES) - 0.5, color="white", linewidth=2.5)
    ax.set_title(title, fontsize=11)
fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="Patient-level Dice")
fig.savefig(MANUSCRIPT_FIGURES / "fig_dice_heatmaps.png", dpi=300, bbox_inches="tight")
plt.show()

# ---------------------------------------------------------------------------------------
# (2) Figure 3.8: how the three box prompts are constructed (patient001, ED, mid slice).
#     Geometry only: no performance values, case fixed in advance (not selected on accuracy).
#     The cascade box uses the U-Net of patient001's own test fold, seed TRAIN_SEEDS[0].
# ---------------------------------------------------------------------------------------
BOX_PATIENT = "patient001"
_z, _img, _lab = mid_slice(BOX_PATIENT, "ED")
_crop = heart_crop(_lab, pad_frac=0.6)
_oracle_boxes = {s: box_with_margin((_lab == LABELS[s]).astype(np.uint8), ORACLE_MARGIN_1024) for s in STRUCTURES}
_myo = myo_boxes(BOX_PATIENT, "ED", _z, _img, _lab, TRAIN_SEEDS[0])

fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
show_slice(axes[0], _img, _crop, overlay=_lab, title="(a) Oracle box per structure (GT extent + 10 px)")
for s in STRUCTURES:
    draw_box(axes[0], _oracle_boxes[s], _lab.shape, _crop, STRUCT_BOX_COLORS[s], label=f"{s} oracle box")
axes[0].legend(loc="lower left", fontsize=8)
show_slice(axes[1], _img, _crop, overlay=np.where(_lab == LABELS["MYO"], LABELS["MYO"], 0),
           title="(b) Myocardium: oracle, cascade, perturbed")
draw_box(axes[1], _myo["oracle"], _lab.shape, _crop, STRUCT_BOX_COLORS["MYO"], "-", label="oracle (GT + 10 px)")
draw_box(axes[1], _myo["cascade"], _lab.shape, _crop, "#d97706", ":", lw=2.4, label="cascade (U-Net mask + 10 px)")
draw_box(axes[1], _myo["perturbed"], _lab.shape, _crop, "#7c3aed", "--", label="perturbed (+U(0,20) px per edge, draw 0)")
axes[1].legend(loc="lower left", fontsize=8)
fig.suptitle(f"{BOX_PATIENT}, ED, slice {_z}", fontsize=11)
fig.tight_layout()
fig.savefig(MANUSCRIPT_FIGURES / "fig3_8_box_construction.png", dpi=300, bbox_inches="tight")
plt.show()

# ---------------------------------------------------------------------------------------
# (1) Figure 1: pipeline overview with real inputs and outputs.
#     Example case patient003, ED, mid-ventricular slice, its own test fold, seed 42.
#     Every cohort number is read from summary.csv / confirmatory_tests.csv.
# ---------------------------------------------------------------------------------------
FIG1_PATIENT, FIG1_SEED = "patient003", TRAIN_SEEDS[0]
_z1, _img1, _lab1 = mid_slice(FIG1_PATIENT, "ED")
_preds1 = all_method_slice_preds(FIG1_PATIENT, "ED", _z1, _img1, _lab1, FIG1_SEED, all_draws=False)
_unet1, _casc1 = _preds1["U-Net"], _preds1["Cascade"]
_crop1 = heart_crop(_lab1, _unet1, _casc1, pad_frac=0.9)
_case_dice = slice_dice(_casc1, _lab1)
_error1 = (_casc1 != _lab1) & ((_casc1 > 0) | (_lab1 > 0))

_unet_d = {s: summary_dice("U-Net", s) for s in STRUCTURES}
_casc_myo = summary_dice("UNet->MedSAM cascade", "MYO")
_margins = [("margin0", 0), ("margin5", 5), ("oracle10", 10), ("margin20", 20)]
_rq1 = _confirm[_confirm["family"] == "RQ1"].set_index("structure")
_rq2 = _confirm[_confirm["family"] == "RQ2"].set_index("structure")
_rq1_pass = [s for s in STRUCTURES if _rq1.loc[s, "verdict"] == "supported"]
_rq1_other = [s for s in STRUCTURES if s not in _rq1_pass]

fig = plt.figure(figsize=(20, 14))
canvas = fig.add_axes([0, 0, 1, 1]); canvas.set_xlim(0, 1); canvas.set_ylim(0, 1); canvas.axis("off")
BLUE, ORANGE, PURPLE = "#1f6feb", "#d97706", "#7c3aed"


def banner(y, color, left, right=""):
    canvas.add_patch(Rectangle((0.01, y), 0.98, 0.026, color=color))
    canvas.text(0.02, y + 0.013, left, color="white", fontsize=15, fontweight="bold", va="center")
    if right:
        canvas.text(0.52, y + 0.013, right, color="white", fontsize=13, va="center")


def step_box(x, y, w, h, title, body, color, face):
    canvas.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.01",
                                    edgecolor=color, facecolor=face, linewidth=2))
    canvas.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=13, fontweight="bold")
    canvas.text(x + w / 2, y + h * 0.34, body, ha="center", va="center", fontsize=10.5)


def arrow(x0, y0, x1, y1, color):
    canvas.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 2.2})


def image_panel(x, y, img01, overlay=None, caption="", crop=None, error=None):
    ax = fig.add_axes([x, y, 0.14, 0.2])
    show_slice(ax, img01, crop if crop is not None else _crop1, overlay=overlay)
    if error is not None:
        y0, x0, y1, x1 = crop if crop is not None else _crop1
        ax.imshow(np.ma.masked_where(~error[y0:y1, x0:x1], error[y0:y1, x0:x1]),
                  cmap=plt.matplotlib.colors.ListedColormap(["#7f0000"]), alpha=0.9, interpolation="nearest")
    canvas.text(x + 0.07, y - 0.018, caption, ha="center", fontsize=12, fontweight="bold")
    return ax


canvas.text(0.5, 0.975, "Frozen MedSAM vs. task-specific U-Net on ACDC cine cardiac MRI: pipeline with real inputs and outputs",
            ha="center", fontsize=18, fontweight="bold")
canvas.text(0.5, 0.952, f"Example: {FIG1_PATIENT}, end-diastole, mid-ventricular slice (fold {_PATIENT_FOLD[FIG1_PATIENT]}, "
            f"seed {FIG1_SEED}). Colours: RV blue, myocardium (MYO) green ring, LV yellow.", ha="center", fontsize=12)

banner(0.905, BLUE, "A   Task-specific 2D U-Net (trained on ACDC)")
image_panel(0.02, 0.69, _img1, caption="Input cine MRI slice")
step_box(0.19, 0.735, 0.12, 0.11, "2D U-Net", f"MONAI, {N_FOLDS} folds x {len(TRAIN_SEEDS)} seeds\nDiceCE loss, {UNET_EPOCHS} epochs", BLUE, "#e8f0fe")
arrow(0.162, 0.79, 0.188, 0.79, BLUE); arrow(0.312, 0.79, 0.343, 0.79, BLUE)
image_panel(0.345, 0.69, _img1, _unet1, "U-Net prediction")
image_panel(0.51, 0.69, _img1, _lab1, "Ground truth (reference)")
canvas.text(0.68, 0.85, "Cohort Dice (n = 100 patients)", color=BLUE, fontsize=14, fontweight="bold")
for k, s in enumerate(["LV", "MYO", "RV"]):
    canvas.text(0.68, 0.815 - 0.028 * k, f"{s:<4} {_unet_d[s]:.3f}", fontsize=13)
canvas.text(0.68, 0.715, f"Clears the {RQ1_DICE_TARGET:.2f} target on {' and '.join(_rq1_pass) or 'no structure'};\n"
            + "; ".join(f"{s} {_rq1.loc[s, 'verdict']} (Holm p = {_rq1.loc[s, 'p_holm']:.3f})" for s in _rq1_other),
            fontsize=11, color="#333333", va="center")

banner(0.62, ORANGE, "B   Automatic cascade (RQ2)", "U-Net mask -> box prompt -> frozen MedSAM")
canvas.plot([0.415, 0.415, 0.25, 0.25], [0.665, 0.633, 0.633, 0.6], color="#8a4b0f", linewidth=2)
arrow(0.25, 0.6, 0.25, 0.545, "#8a4b0f")
step_box(0.19, 0.43, 0.12, 0.11, "Box from U-Net", "tight extent of mask\n+10 px margin", ORANGE, "#fff4e5")
step_box(0.345, 0.43, 0.14, 0.11, "Frozen MedSAM", "ViT-B, used as released\nno ACDC fine-tuning", ORANGE, "#fff4e5")
arrow(0.312, 0.485, 0.343, 0.485, ORANGE); arrow(0.487, 0.485, 0.508, 0.485, ORANGE)
image_panel(0.51, 0.40, _img1, _casc1, "Cascade prediction")
arrow(0.652, 0.485, 0.673, 0.485, ORANGE)
image_panel(0.675, 0.40, _img1, None, "Error map vs ground truth", error=_error1)
canvas.text(0.84, 0.575, "This case", color=ORANGE, fontsize=14, fontweight="bold")
canvas.text(0.84, 0.545, "  ".join(f"{s} {_case_dice[s]:.2f}" for s in ("RV", "LV") if s in _case_dice), fontsize=12)
canvas.text(0.84, 0.52, f"MYO {_case_dice.get('MYO', np.nan):.2f}", fontsize=12)
canvas.text(0.84, 0.475, "Cohort MYO Dice", color=ORANGE, fontsize=14, fontweight="bold")
canvas.text(0.84, 0.445, f"U-Net {_unet_d['MYO']:.3f} -> cascade {_casc_myo:.3f}", fontsize=12)
canvas.text(0.84, 0.41, f"RV: {_rq2.loc['RV', 'verdict']}\n(Holm p = {_rq2.loc['RV', 'p_holm']:.3f})", fontsize=11, color="#333333")

banner(0.33, PURPLE, "C   Box-precision test (RQ3)", "ground-truth (oracle) box vs loosened (perturbed) box")
_zb, _imgb, _labb = mid_slice(BOX_PATIENT, "ED")
_cropb = heart_crop(_labb, pad_frac=0.6)
image_panel(0.02, 0.11, _img1, _lab1, "Ground-truth masks")
arrow(0.162, 0.21, 0.183, 0.21, PURPLE)
axb = image_panel(0.185, 0.11, _imgb, np.where(_labb == LABELS["MYO"], LABELS["MYO"], 0),
                  f"MYO box prompts ({BOX_PATIENT})", crop=_cropb)
_myob = myo_boxes(BOX_PATIENT, "ED", _zb, _imgb, _labb, TRAIN_SEEDS[0])
draw_box(axb, _myob["oracle"], _labb.shape, _cropb, "#d62728", "-")
draw_box(axb, _myob["perturbed"], _labb.shape, _cropb, "#1f6feb", "--")
canvas.text(0.255, 0.075, "solid = oracle, dashed = perturbed", ha="center", fontsize=10.5)
arrow(0.327, 0.21, 0.348, 0.21, PURPLE)
step_box(0.35, 0.155, 0.14, 0.11, "Frozen MedSAM", "oracle: GT box +10 px\nperturbed: +U(0,20) px/edge", PURPLE, "#f3ecff")
arrow(0.492, 0.21, 0.513, 0.21, PURPLE)
axm = fig.add_axes([0.54, 0.12, 0.17, 0.18])
for s in STRUCTURES:
    rows = [_summary[(_summary["method"] == m) & (_summary["structure"] == s)].iloc[0] for m, _ in _margins]
    means = np.array([r["dice_mean"] for r in rows])
    axm.errorbar([v for _, v in _margins], means,
                 yerr=[means - np.array([r["dice_ci_lo"] for r in rows]), np.array([r["dice_ci_hi"] for r in rows]) - means],
                 marker="o", capsize=3, color=STRUCT_BOX_COLORS[s], label=s)
axm.set_xlabel("box margin (px)", fontsize=9); axm.set_ylabel("patient-level Dice (95% CI)", fontsize=9)
axm.set_xticks([v for _, v in _margins]); axm.tick_params(labelsize=8); axm.legend(fontsize=8); axm.grid(alpha=0.3)
canvas.text(0.625, 0.075, "Dice vs box margin (real results)", ha="center", fontsize=12, fontweight="bold")
canvas.text(0.73, 0.29, "Myocardium Dice", color=PURPLE, fontsize=14, fontweight="bold")
for k, (m, v) in enumerate([("margin0", "0 px margin"), ("margin20", "20 px margin"), ("oracle10", "Oracle box (10 px)")]):
    canvas.text(0.73, 0.26 - 0.027 * k, f"{v}: {summary_dice(m, 'MYO'):.3f}", fontsize=12)
canvas.text(0.73, 0.15, "A tight box around a thin ring\nencloses mostly non-myocardium;\n"
            "loosening the box recovers part\nof the gap to the U-Net.", fontsize=11, color="#333333", va="center")
canvas.text(0.5, 0.025, "All panels are rendered directly from the run's cached slices, checkpoints and tables. "
            "Dice values are patient-level means over 5-fold CV x 3 seeds unless marked \"this case\".",
            ha="center", fontsize=10.5, color="#444444")
fig.savefig(MANUSCRIPT_FIGURES / "fig1_pipeline_block_diagram.png", dpi=200)
plt.show()
print("Fig. 1 case:", FIG1_PATIENT, "slice", _z1, "| this-case Dice:", {k: round(v, 3) for k, v in _case_dice.items()})
print("Manuscript figures written to", rel(MANUSCRIPT_FIGURES))
