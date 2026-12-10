r"""Qualitative figure for the M&Ms external test: one representative subject per vendor.

    python revision_media\make_qualitative_mnms.py --cv-dir outputs\cv --nnunet-mnms-dir outputs\revision_media\mnms\nnunet_pred

Per vendor (A-D) the subject whose MedSAM-GAPD myocardial Dice (U-Net boxes, mnms_subject_avg.csv)
is closest to the vendor median is chosen -- a typical case, not a best case. On its end-diastolic
mid-ventricular slice (largest ground-truth myocardium) the figure shows:
    image | ground truth | U-Net | MedSAM, conventional | MedSAM, GAPD | nnU-Net
U-Net and nnU-Net are the fold-0 models (U-Net seed = first training seed); both MedSAM columns are
prompted by that U-Net, exactly as in the run (box margin from the notebook; GAPD epicardial margin
frozen on ACDC, margin_selection.json). Dashed boxes show the prompts: the myocardium box for the
conventional column, the epicardial and LV boxes for GAPD. Slice-level Dice of the myocardium is
printed in each panel.

Writes outputs/revision_media/figures/fig_mnms_qualitative.png and .pdf, plus a CSV of the choices.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RV, MYO, LV = 1, 2, 3
COL = {RV: (0.15, 0.45, 0.95), MYO: (0.10, 0.75, 0.30), LV: (0.95, 0.25, 0.20)}
VENDOR_NAME = {"A": "Siemens", "B": "Philips", "C": "GE", "D": "Canon"}


def dice2d(a, b, k):
    a, b = a == k, b == k
    s = a.sum() + b.sum()
    return float("nan") if s == 0 else 2.0 * (a & b).sum() / s


def crop_box(gt, pad=28):
    ys, xs = np.nonzero(gt)
    H, W = gt.shape
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad, xs.min() - pad, xs.max() + pad
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = max(0, cy - side // 2), max(0, cx - side // 2)
    return y0, min(H, y0 + side), x0, min(W, x0 + side)


def overlay(img, lab, alpha=0.45):
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32)
    for k, c in COL.items():
        m = lab == k
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(c, np.float32)
    return np.clip(rgb, 0, 1)


def plot(cases, out_png, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    cols = ["Image", "Ground truth", "U-Net", "MedSAM, conventional", "MedSAM, GAPD", "nnU-Net"]
    keys = [None, "gt", "unet", "conv", "gapd", "nnunet"]
    fig, axes = plt.subplots(len(cases), len(cols), figsize=(2.05 * len(cols), 2.1 * len(cases)))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(cases):
        y0, y1, x0, x1 = c["crop"]
        img = c["img"][y0:y1, x0:x1]
        for j, (title, k) in enumerate(zip(cols, keys)):
            ax = axes[r, j]
            ax.set_xticks([]), ax.set_yticks([])
            if k is None:
                ax.imshow(img, cmap="gray", vmin=0, vmax=1)
                ax.set_ylabel(f"Vendor {c['vendor']}\n({VENDOR_NAME.get(c['vendor'], '')})", fontsize=8)
            else:
                ax.imshow(overlay(img, c[k][y0:y1, x0:x1]))
                if k != "gt":
                    ax.text(0.03, 0.04, f"MYO {c['dice'][k]:.2f}", transform=ax.transAxes, fontsize=7,
                            color="white", bbox=dict(facecolor="black", alpha=0.55, pad=1.5, lw=0))
                for (bx, colour) in c["boxes"].get(k, []):
                    bx0, by0, bx1, by1 = bx
                    ax.add_patch(patches.Rectangle((bx0 - x0, by0 - y0), bx1 - bx0, by1 - by0, fill=False,
                                                   ec=colour, lw=1.0, ls="--"))
            ax.set_xlim(0, x1 - x0), ax.set_ylim(y1 - y0, 0)
            if r == 0:
                ax.set_title(title, fontsize=8)
    handles = [patches.Patch(color=COL[k], label=n) for k, n in ((RV, "RV"), (MYO, "MYO"), (LV, "LV"))]
    handles += [patches.Patch(fill=False, ec="yellow", ls="--", label="MYO box (conventional)"),
                patches.Patch(fill=False, ec="cyan", ls="--", label="epicardial box (GAPD)"),
                patches.Patch(fill=False, ec="magenta", ls="--", label="LV box (GAPD)")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--notebook", default=None)
    ap.add_argument("--cv-dir", default=None)
    ap.add_argument("--nnunet-mnms-dir", required=True)
    ap.add_argument("--subjects", default=None, help="override: four codes, comma-separated, vendors A,B,C,D")
    a = ap.parse_args()

    from common import find_cv_dir, gpu_check, load_notebook_namespace, out_dir, start_log
    from gapd import compose_argmax, compose_gapd, source_masks
    root = Path(a.root).resolve()
    start_log(root, "mnms_qualitative")
    gpu_check()
    cv_dir = find_cv_dir(root, a.cv_dir)
    ns = load_notebook_namespace(root, a.notebook, cv_dir)
    THR, BASE_M = ns["MEDSAM_THRESHOLD"], ns["ORACLE_MARGIN_1024"]
    seed0 = list(ns["TRAIN_SEEDS"])[0]
    m_epi = int(json.loads((out_dir(root, "acdc") / "margin_selection.json").read_text())["backends"]["medsam"]["m_all"])

    mdir = out_dir(root, "mnms")
    avg = pd.read_csv(mdir / "mnms_subject_avg.csv")
    sel = avg[(avg.backend == "medsam") & (avg.source == "unet") & (avg.strategy == "gapd_fixed") & (avg.structure == "MYO")]
    if a.subjects:
        codes = a.subjects.split(",")
        picks = [(sel[sel.subject == c].vendor.iloc[0], c) for c in codes]
    else:
        picks = []
        for v, g in sel.groupby("vendor"):
            med = g.dice.median()
            picks.append((v, g.iloc[(g.dice - med).abs().argsort().iloc[0]].subject))
    print("chosen (vendor, subject):", picks)

    from backends import build_backends
    from sources import NNUNetPredictions, UNetBank
    be = build_backends(["medsam"], ns, medsam_disk_cache=False)[0]
    unets = UNetBank(ns, cv_dir)
    nnu = NNUNetPredictions(Path(a.nnunet_mnms_dir), "mnms")
    box = ns["box_with_margin"]

    cases, log = [], []
    for vendor, code in sorted(picks):
        d = np.load(mdir / "cache" / f"{code}.npz", allow_pickle=True)
        metas = json.loads(str(d["metas"]))
        ed = [i for i, m in enumerate(metas) if m["role"] == "ED"]
        i = max(ed, key=lambda i: int((np.asarray(d["labels"][i]) == MYO).sum()))
        z = ed.index(i)
        img = np.asarray(d["images"][i], np.float32)
        gt = np.asarray(d["labels"][i], np.uint8)
        H, W = gt.shape
        un = unets.predict_slice(0, seed0, img).astype(np.uint8)
        nn = nnu.volume(f"{code}_ED", 0)[:, :, z].astype(np.uint8)
        ctx = be.prepare(img, None)
        sm = source_masks(un)
        b = {k: box(sm[k].astype(np.uint8), BASE_M) for k in ("RV", "MYO", "LV", "LVg")}
        b["EPI"] = box(sm["EPI"].astype(np.uint8), m_epi)
        pr = {k: (None if bx is None else be.prob(ctx, bx, (H, W))) for k, bx in b.items()}
        conv = compose_argmax(pr["RV"], pr["MYO"], pr["LV"], (H, W), THR)
        gapd = compose_gapd(pr["RV"], pr["EPI"], pr["LVg"], (H, W), THR, cleanup=True)
        to_px = lambda bx: None if bx is None else (np.asarray(bx, float) * np.array([W, H, W, H]) / 1024.0)
        labs = {"gt": gt, "unet": un, "conv": conv, "gapd": gapd, "nnunet": nn}
        boxes = {"conv": [(to_px(b["MYO"]), "yellow")] if b["MYO"] is not None else [],
                 "gapd": [(to_px(b[k]), c) for k, c in (("EPI", "cyan"), ("LVg", "magenta")) if b[k] is not None]}
        dice = {k: dice2d(v, gt, MYO) for k, v in labs.items() if k != "gt"}
        cases.append({"vendor": vendor, "img": img, **labs, "boxes": boxes, "dice": dice,
                      "crop": crop_box(gt > 0)})
        log.append({"vendor": vendor, "subject": code, "frame": "ED", "slice": z,
                    **{f"myo_dice_{k}": round(v, 4) for k, v in dice.items()}})
        print(f"  {vendor} {code} ED slice {z}: " + ", ".join(f"{k} {v:.3f}" for k, v in dice.items()))

    fdir = out_dir(root, "figures")
    plot(cases, fdir / "fig_mnms_qualitative.png", fdir / "fig_mnms_qualitative.pdf")
    pd.DataFrame(log).to_csv(fdir / "fig_mnms_qualitative_cases.csv", index=False)
    print("wrote", fdir / "fig_mnms_qualitative.png")


if __name__ == "__main__":
    main()
