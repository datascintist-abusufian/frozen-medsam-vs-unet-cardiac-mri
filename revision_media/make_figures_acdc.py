r"""Journal figures for the revision (ACDC part), drawn from the files run_acdc_prompting.py wrote.

    python revision_media\make_figures_acdc.py

Reads   outputs/revision_media/acdc/acdc_patient_seedavg.csv, acdc_summary.csv, margin_selection.json
Writes  outputs/revision_media/figures/
          fig_gapd_margin.png/.pdf     oracle-prompt Dice vs epicardial margin, selected margin marked
          fig_gapd_paired.png/.pdf     per-patient Dice, conventional vs GAPD (U-Net-cascade boxes)
          fig_acdc_methods.png/.pdf    mean Dice with 95% CI for every method, per structure
          fig_acdc_hd95.png/.pdf       the same for HD95
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
args = ap.parse_args()
ACDC = Path(args.root) / "outputs" / "revision_media" / "acdc"
FIG = Path(args.root) / "outputs" / "revision_media" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

STRUCT = ["RV", "MYO", "LV"]
BACK = {"medsam": ("MedSAM", "#1f5fa8"), "medsam2": ("MedSAM2", "#c2571a")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})

pat = pd.read_csv(ACDC / "acdc_patient_seedavg.csv")
summ = pd.read_csv(ACDC / "acdc_summary.csv")
sel = json.loads((ACDC / "margin_selection.json").read_text())["backends"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


# ---------------------------------------------------------------- 1. margin curves (oracle prompts)
g = pat[(pat.source == "oracle") & pat.strategy.str.match(r"^gapd_m\d+$")].copy()
g["m"] = g.strategy.str.replace("gapd_m", "").astype(int)
fig, axes = plt.subplots(1, 4, figsize=(10, 2.6), sharex=True)
for be, (lab, col) in BACK.items():
    b = g[g.backend == be]
    if b.empty:
        continue
    m_star = sel[be]["m_all"]
    for ax, s in zip(axes[:3], STRUCT):
        c = b[b.structure == s].groupby("m").dice.mean()
        ax.plot(c.index, c.values, "-o", ms=3, color=col, label=lab)
        ax.plot([m_star], [c.loc[m_star]], "s", ms=7, mfc="none", mec=col, mew=1.5)
    c = b.groupby(["patient", "m"]).dice.mean().groupby("m").mean()
    axes[3].plot(c.index, c.values, "-o", ms=3, color=col, label=lab)
    axes[3].plot([m_star], [c.loc[m_star]], "s", ms=7, mfc="none", mec=col, mew=1.5)
for ax, t in zip(axes, STRUCT + ["Mean of RV, MYO, LV\n(selection criterion)"]):
    ax.set_title(t)
    ax.set_xlabel("epicardial margin (px)")
axes[0].set_ylabel("Dice (oracle prompts)")
axes[3].legend(frameon=False, loc="lower right")
fig.tight_layout()
save(fig, "fig_gapd_margin")

# ---------------------------------------------------------------- 2. paired per-patient scatter
fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.6))
for r, (be, (lab, col)) in enumerate(BACK.items()):
    for c, s in enumerate(STRUCT):
        ax = axes[r, c]
        x = pat[(pat.backend == be) & (pat.source == "unet") & (pat.strategy == "paper_argmax") &
                (pat.structure == s)].set_index("patient").dice
        y = pat[(pat.backend == be) & (pat.source == "unet") & (pat.strategy == "gapd_selected") &
                (pat.structure == s)].set_index("patient").dice
        k = x.index.intersection(y.index)
        if len(k) == 0:
            ax.set_visible(False)
            continue
        ax.scatter(x.loc[k], y.loc[k], s=10, color=col, alpha=0.7, lw=0)
        lo = min(x.loc[k].min(), y.loc[k].min(), 0.3)
        ax.plot([lo, 1], [lo, 1], color="0.5", lw=0.8, ls="--")
        ax.set_xlim(lo, 1)
        ax.set_ylim(lo, 1)
        ax.set_aspect("equal")
        up = int((y.loc[k] > x.loc[k]).sum())
        ax.text(0.04, 0.95, f"{lab} {s}\nGAPD better: {up}/{len(k)}", transform=ax.transAxes, va="top")
        if r == 1:
            ax.set_xlabel("conventional prompting (Dice)")
        if c == 0:
            ax.set_ylabel("GAPD (Dice)")
fig.tight_layout()
save(fig, "fig_gapd_paired")

# ---------------------------------------------------------------- 3/4. method overview
METHODS = [
    ("segmenter", "unet", "segmenter", "U-Net"),
    ("segmenter", "nnunet", "segmenter", "nnU-Net"),
    ("medsam", "unet", "paper_argmax", "MedSAM, conventional (U-Net boxes)"),
    ("medsam", "unet", "gapd_selected", "MedSAM, GAPD (U-Net boxes)"),
    ("medsam", "nnunet", "gapd_selected", "MedSAM, GAPD (nnU-Net boxes)"),
    ("medsam", "oracle", "paper_argmax", "MedSAM, conventional (oracle boxes)"),
    ("medsam", "oracle", "gapd_selected", "MedSAM, GAPD (oracle boxes)"),
    ("medsam2", "unet", "paper_argmax", "MedSAM2, conventional (U-Net boxes)"),
    ("medsam2", "unet", "gapd_selected", "MedSAM2, GAPD (U-Net boxes)"),
    ("medsam2", "oracle", "paper_argmax", "MedSAM2, conventional (oracle boxes)"),
]


def colour(be):
    return BACK[be][1] if be in BACK else "0.15"


for metric, name, xlab in (("dice", "fig_acdc_methods", "Dice (mean, 95% CI)"),
                           ("hd95", "fig_acdc_hd95", "HD95 in mm (mean, 95% CI)")):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, s in zip(axes, STRUCT):
        for i, (be, src, st, lab) in enumerate(METHODS):
            r = summ[(summ.backend == be) & (summ.source == src) & (summ.strategy == st) &
                     (summ.structure == s) & (summ.metric == metric)]
            if r.empty:
                continue
            r = r.iloc[0]
            mk = "s" if "GAPD" in lab else ("D" if be == "segmenter" else "o")
            ax.errorbar(r["mean"], i, xerr=[[r["mean"] - r.ci_lo], [r.ci_hi - r["mean"]]], fmt=mk, ms=4,
                        color=colour(be), mfc="white" if "oracle" in lab else colour(be), capsize=2, lw=1)
        ax.set_title(s)
        ax.set_xlabel(xlab)
        ax.grid(axis="x", color="0.9", lw=0.6)
    axes[0].set_yticks(range(len(METHODS)))
    axes[0].set_yticklabels([m[3] for m in METHODS])
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, name)

print("done:", FIG)
