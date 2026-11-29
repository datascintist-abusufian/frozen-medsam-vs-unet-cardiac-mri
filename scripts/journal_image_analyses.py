# Section 14. Image-level analyses requested for the journal version
# (1) multi-method qualitative comparison at basal / mid / apical slices, ED and ES
# (2) per-patient Dice and HD95 distributions for all four methods
# (3) Dice as a function of slice position (base -> apex)
#
# Runs after Sections 1-13 on the completed full run. Reuses the cached slices, the cached
# MedSAM image embeddings, the trained fold/seed checkpoints and the exact box constructions
# of the main pipeline, so every number is consistent with the paper's tables. Nothing here
# feeds the confirmatory RQ1-RQ3 verdicts (exploratory, descriptive only).

import random
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

FINAL_RUN_ROOT = ROOT / "outputs" / "cv_v2_final"
JOURNAL_FIGURES = FINAL_RUN_ROOT / "figures_journal"
JOURNAL_FIGURES.mkdir(parents=True, exist_ok=True)
JOURNAL_TABLES = FINAL_RUN_ROOT / "tables"
JOURNAL_TABLES.mkdir(parents=True, exist_ok=True)

METHODS_4 = [("U-Net", "U-Net"), ("UNet->MedSAM cascade", "Cascade"),
             ("oracle10", "Oracle box"), ("perturbed", "Perturbed box")]
METHOD_COLORS = {"U-Net": "#1f6feb", "Cascade": "#d97706",
                 "Oracle box": "#7c3aed", "Perturbed box": "#0f9d58"}
# Label overlay: 0 transparent, RV blue, MYO green, LV yellow (as in Figure 1)
OVERLAY_CMAP = ListedColormap([(0, 0, 0, 0), (0.12, 0.47, 0.90, 0.55),
                               (0.18, 0.75, 0.35, 0.55), (0.98, 0.85, 0.10, 0.55)])

with open(FINAL_RUN_ROOT / "cv" / "folds.json") as fh:
    _FOLDS = json.load(fh)["folds"]
_PATIENT_FOLD = {name: fi for fi, names in enumerate(_FOLDS) for name in names}
_PDIRS = {p.name: p for p in cv_patients_all}
_MODEL_CACHE = {}


def load_fold_seed_unet(fold_idx: int, seed: int):
    key = (fold_idx, seed)
    if key not in _MODEL_CACHE:
        model = build_unet()
        ckpt = FINAL_RUN_ROOT / "cv" / f"fold_{fold_idx:02d}" / f"seed_{seed}" / "unet.pt"
        state = torch.load(str(ckpt), map_location=DEVICE)
        model.load_state_dict(state["state_dict"])
        model.eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def unet_slice_pred(model, img01: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        logits = model(resize_image(img01, UNET_IMG_SIZE)[None].to(DEVICE))
        up = F.interpolate(logits, size=img01.shape, mode="bilinear", align_corners=False)
        return torch.argmax(up, dim=1)[0].cpu().numpy().astype(np.uint8)


def load_patient_slices(patient: str):
    """Cached, normalised slices of one patient grouped by phase, in acquisition order."""
    data = np.load(PATHS["cache"] / f"{patient}.npz", allow_pickle=True)
    images, labels = list(data["images"]), list(data["labels"])
    metas = json.loads(str(data["metas"]))
    by_role = {}
    for img01, lab, m in zip(images, labels, metas):
        by_role.setdefault(m["role"], []).append((np.asarray(img01, dtype=np.float32),
                                                  np.asarray(lab).astype(np.uint8)))
    return by_role


def slice_positions(labs):
    """Relative position 0 (base) -> 1 (apex) over slices containing any labelled structure.
    The apex end is identified from the data (smaller ground-truth LV cavity area), so the
    result does not depend on the acquisition order stored in the NIfTI header."""
    heart = [z for z, lab in enumerate(labs) if (lab > 0).any()]
    if len(heart) < 2:
        return {z: 0.5 for z in heart}
    lv_area = [int((labs[z] == LABELS["LV"]).sum()) for z in heart]
    k = max(1, len(heart) // 3)
    apex_at_end = np.mean(lv_area[-k:]) < np.mean(lv_area[:k])
    pos = {}
    for i, z in enumerate(heart):
        r = i / (len(heart) - 1)
        pos[z] = r if apex_at_end else 1.0 - r
    return pos


def position_bin(r: float) -> str:
    return "basal" if r < 1 / 3 else ("mid" if r <= 2 / 3 else "apical")


def all_method_slice_preds(patient: str, role: str, z: int, img01, lab, seed: int,
                           all_draws: bool = False, include_gt: bool = True):
    """Label maps for U-Net, cascade, oracle and perturbed on one slice, built exactly as in
    the main pipeline (same margins, same SHA-256-seeded perturbation draws, same embedding
    cache key). Perturbed returns one map per draw (all draws, or draw 0 only)."""
    H, W = lab.shape
    model = load_fold_seed_unet(_PATIENT_FOLD[patient], seed)
    unet_pred = unet_slice_pred(model, img01)
    unet_masks = {s: (unet_pred == LABELS[s]).astype(np.uint8) for s in STRUCTURES}
    gt_masks = {s: (lab == LABELS[s]).astype(np.uint8) for s in STRUCTURES}
    jobs = {"cascade": {s: box_with_margin(unet_masks[s], ORACLE_MARGIN_1024) for s in STRUCTURES}}
    draws = range(PERTURB_DRAWS) if all_draws else range(1)
    if include_gt:
        jobs["oracle10"] = {s: box_with_margin(gt_masks[s], ORACLE_MARGIN_1024) for s in STRUCTURES}
    for d in (draws if include_gt else []):
        jobs[f"perturb{d}"] = {}
        for s in STRUCTURES:
            rng = random.Random(sha256_seed(patient, role, s, z, d, "perturb"))
            jobs[f"perturb{d}"][s] = box_perturbed(gt_masks[s], rng)
    embed = medsam_embed_slice_cached(img01, f"{patient}_{role}_{z}")
    out = medsam_multi_condition_slice(embed, jobs, (H, W), prob_keep=frozenset())
    res = {"U-Net": unet_pred, "Cascade": out["cascade"][0]}
    if include_gt:
        res["Oracle box"] = out["oracle10"][0]
        res["Perturbed box"] = [out[f"perturb{d}"][0] for d in draws]
    return res


# ---------------------------------------------------------------------------------------
# (2) Per-patient distributions (seed-averaged patient-level values, n = 100 per method)
# ---------------------------------------------------------------------------------------
_ppm = pd.read_csv(JOURNAL_TABLES / "per_patient_metrics.csv")
fig, axes = plt.subplots(2, len(STRUCTURES), figsize=(15, 8.5))
for row, (metric, ylab) in enumerate([("dice", "Patient-level Dice"), ("hd95", "Patient-level HD95 (mm)")]):
    for col, s in enumerate(STRUCTURES):
        ax = axes[row, col]
        data, names = [], []
        for key, name in METHODS_4:
            v = _ppm[(_ppm["method"] == key) & (_ppm["structure"] == s)][metric].dropna().to_numpy()
            data.append(v); names.append(name)
        parts = ax.violinplot(data, showextrema=False, widths=0.8)
        for body, name in zip(parts["bodies"], names):
            body.set_facecolor(METHOD_COLORS[name]); body.set_alpha(0.25)
        ax.boxplot(data, widths=0.22, showfliers=False, medianprops={"color": "black"})
        rng_j = np.random.default_rng(0)
        for i, (v, name) in enumerate(zip(data, names), start=1):
            ax.scatter(i + rng_j.uniform(-0.12, 0.12, len(v)), v, s=6, alpha=0.5,
                       color=METHOD_COLORS[name], linewidths=0)
        ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels(names, fontsize=9)
        if row == 0:
            ax.set_title(s, fontsize=12, fontweight="bold"); ax.set_ylim(0, 1)
        if col == 0:
            ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(JOURNAL_FIGURES / "fig_per_patient_distributions.png", dpi=300)
plt.show()

# ---------------------------------------------------------------------------------------
# (3) Slice-position analysis: every heart-containing slice of all 100 patients, ED and ES,
#     U-Net and cascade averaged over all training seeds, perturbed averaged over all draws
# ---------------------------------------------------------------------------------------
_slice_rows = []
for patient in tqdm(sorted(_PATIENT_FOLD), desc="slice-position analysis"):
    for role, items in load_patient_slices(patient).items():
        labs = [lab for _, lab in items]
        pos = slice_positions(labs)
        for z, (img01, lab) in enumerate(items):
            if z not in pos:
                continue
            per_seed = {"U-Net": {s: [] for s in STRUCTURES}, "Cascade": {s: [] for s in STRUCTURES}}
            for seed in ACTIVE_SEEDS:
                first = seed == ACTIVE_SEEDS[0]
                preds = all_method_slice_preds(patient, role, z, img01, lab, seed,
                                               all_draws=first, include_gt=first)
                for meth in ("U-Net", "Cascade"):
                    for s in STRUCTURES:
                        if (lab == LABELS[s]).any():
                            per_seed[meth][s].append(binary_dice(preds[meth] == LABELS[s], lab == LABELS[s]))
                if first:
                    gt_only = preds
            for s in STRUCTURES:
                gt_s = lab == LABELS[s]
                if not gt_s.any():
                    continue
                vals = {"U-Net": float(np.mean(per_seed["U-Net"][s])),
                        "Cascade": float(np.mean(per_seed["Cascade"][s])),
                        "Oracle box": float(binary_dice(gt_only["Oracle box"] == LABELS[s], gt_s)),
                        "Perturbed box": float(np.mean([binary_dice(p == LABELS[s], gt_s)
                                                        for p in gt_only["Perturbed box"]]))}
                for meth, v in vals.items():
                    _slice_rows.append({"patient": patient, "role": role, "z": z,
                                        "rel_position": pos[z], "position": position_bin(pos[z]),
                                        "structure": s, "method": meth, "dice": v})
slice_df = pd.DataFrame(_slice_rows)
slice_df.to_csv(JOURNAL_TABLES / "slice_level_dice.csv", index=False)

# patient-level averaging within each position bin, then 95% patient-level bootstrap CI
_bin_patient = (slice_df.groupby(["method", "structure", "position", "patient"])["dice"]
                .mean().reset_index())
_bin_rows = []
for (meth, s, posn), sub in _bin_patient.groupby(["method", "structure", "position"]):
    _, lo, hi = bootstrap_ci(sub["dice"].to_numpy())
    _bin_rows.append({"method": meth, "structure": s, "position": posn, "n_patients": len(sub),
                      "dice_mean": sub["dice"].mean(), "dice_ci_lo": lo, "dice_ci_hi": hi})
bin_df = pd.DataFrame(_bin_rows)
bin_df.to_csv(JOURNAL_TABLES / "slice_position_summary.csv", index=False)
print(bin_df.pivot_table(index=["structure", "method"], columns="position", values="dice_mean")
      [["basal", "mid", "apical"]].round(3))

_order = ["basal", "mid", "apical"]
fig, axes = plt.subplots(1, len(STRUCTURES), figsize=(15, 4.6), sharey=True)
for col, s in enumerate(STRUCTURES):
    ax = axes[col]
    for k, (_, name) in enumerate(METHODS_4):
        sub = bin_df[(bin_df["method"] == name) & (bin_df["structure"] == s)].set_index("position").reindex(_order)
        x = np.arange(3) + (k - 1.5) * 0.08
        ax.errorbar(x, sub["dice_mean"], yerr=[sub["dice_mean"] - sub["dice_ci_lo"], sub["dice_ci_hi"] - sub["dice_mean"]],
                    marker="o", capsize=3, color=METHOD_COLORS[name], label=name)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Basal", "Mid", "Apical"])
    ax.set_title(s, fontsize=12, fontweight="bold"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    if col == 0:
        ax.set_ylabel("Slice Dice (patient-averaged, 95% CI)")
axes[-1].legend(loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(JOURNAL_FIGURES / "fig_slice_position.png", dpi=300)
plt.show()

# ---------------------------------------------------------------------------------------
# (1) Qualitative comparison of all methods at basal / mid / apical slices, ED and ES.
#     Predeclared case: the patient whose mean cascade Dice is closest to the cohort median
#     (the same "typical" case rule as the Section 13 gallery), training seed TRAIN_SEEDS[0],
#     perturbation draw 0. Panels are cropped to the heart for visibility.
# ---------------------------------------------------------------------------------------
_casc = _ppm[_ppm["method"] == "UNet->MedSAM cascade"]
_mean_casc = _casc.groupby("patient")["dice"].mean()
QUAL_PATIENT = (_mean_casc - _mean_casc.median()).abs().idxmin()
_by_role = load_patient_slices(QUAL_PATIENT)
_cols = ["Input", "Ground truth", "U-Net", "Cascade", "Oracle box", "Perturbed box"]
_rows = []
for role in ("ED", "ES"):
    items = _by_role[role]
    pos = slice_positions([lab for _, lab in items])
    for target, name in [(0.0, "basal"), (0.5, "mid"), (1.0, "apical")]:
        z = min(pos, key=lambda zz: abs(pos[zz] - target))
        _rows.append((role, name, z))

fig, axes = plt.subplots(len(_rows), len(_cols), figsize=(2.6 * len(_cols), 2.6 * len(_rows)))
for r, (role, name, z) in enumerate(_rows):
    img01, lab = _by_role[role][z]
    preds = all_method_slice_preds(QUAL_PATIENT, role, z, img01, lab, TRAIN_SEEDS[0], all_draws=False)
    maps = {"Ground truth": lab, "U-Net": preds["U-Net"], "Cascade": preds["Cascade"],
            "Oracle box": preds["Oracle box"], "Perturbed box": preds["Perturbed box"][0]}
    union = np.argwhere(sum((_m > 0) for _m in maps.values()))
    if len(union):
        (y0, x0), (y1, x1) = union.min(0), union.max(0)
        pad = int(0.35 * max(y1 - y0, x1 - x0)) + 8
        y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
        y1, x1 = min(lab.shape[0], y1 + pad), min(lab.shape[1], x1 + pad)
    else:
        y0, x0, y1, x1 = 0, 0, lab.shape[0], lab.shape[1]
    for c, col in enumerate(_cols):
        ax = axes[r, c]
        ax.imshow(img01[y0:y1, x0:x1], cmap="gray")
        if col != "Input":
            ax.imshow(maps[col][y0:y1, x0:x1], cmap=OVERLAY_CMAP, vmin=0, vmax=3, interpolation="nearest")
            if col != "Ground truth":
                d = {s: binary_dice(maps[col] == LABELS[s], lab == LABELS[s]) if (lab == LABELS[s]).any() else np.nan
                     for s in STRUCTURES}
                txt = "  ".join(f"{s} {v:.2f}" for s, v in d.items() if not np.isnan(v))
                ax.text(0.02, 0.02, txt, transform=ax.transAxes, fontsize=6.5, color="white",
                        bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "linewidth": 0})
        if r == 0:
            ax.set_title(col, fontsize=11, fontweight="bold")
        if c == 0:
            ax.set_ylabel(f"{role}, {name}\n(slice {z})", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(JOURNAL_FIGURES / "fig_qualitative_all_methods.png", dpi=300)
plt.show()
print("Qualitative case:", QUAL_PATIENT)
print("Journal figures written to", rel(JOURNAL_FIGURES))
