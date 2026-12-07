r"""ACDC (100 labelled patients, the paper's 5 folds): structure-aware prompting for frozen
MedSAM and MedSAM2, with prompts from ground truth, the paper's 15 U-Nets and nnU-Net.

For every patient, phase and slice, and for every backend x prompt source, it builds the boxes of
gapd.gapd_box_jobs, runs the frozen model once per distinct box, and composes label maps with
every strategy in gapd.all_strategies (paper_argmax, hierarchy, gapd_raw_m*, gapd_m*). It also
scores the segmenters that supplied the prompts (U-Net per seed, nnU-Net) on the same patients,
so every number in the revised paper comes from one consistent run.

Then, per backend, it selects the epicardial margin m* for each held-out fold from that fold's
80 development patients only (oracle boxes, mean RV/MYO/LV Dice; gapd.select_margin), and a single
m*_all from all 100 patients, which is frozen for the M&Ms external test (PROTOCOL_v3.md).

Resumable: one JSON per patient in outputs/revision_media/acdc/patients/.

PowerShell, from the project folder that holds the notebook:
    python revision_media\run_acdc_prompting.py --backends medsam,medsam2 `
        --medsam2-ckpt checkpoints\MedSAM2_latest.pt `
        --nnunet-dir $env:nnUNet_results\Dataset201_ACDC100\nnUNetTrainer_250epochs__nnUNetPlans__2d
Pilot (3 patients, MedSAM only):
    python revision_media\run_acdc_prompting.py --backends medsam --sources oracle,unet --limit 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from common import (find_cv_dir, gpu_check, load_notebook_namespace, out_dir,  # noqa: E402
                    protocol_record, start_log)
from gapd import all_strategies, gapd_box_jobs, select_margin, source_masks  # noqa: E402
from stats_core import bootstrap_ci  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--notebook", default=None)
ap.add_argument("--cv-dir", default=None, help="run folder with folds.json and the 15 U-Nets")
ap.add_argument("--backends", default="medsam,medsam2")
ap.add_argument("--medsam2-ckpt", default=None)
ap.add_argument("--medsam2-config", default="configs/sam2.1_hiera_t512.yaml")
ap.add_argument("--sources", default="oracle,unet,nnunet")
ap.add_argument("--nnunet-dir", default=None, help="nnU-Net trainer folder holding fold_k/validation")
ap.add_argument("--epi-margins", default="0,5,10,15,20,30,40")
ap.add_argument("--limit", type=int, default=0, help="pilot: first N patients only")
ap.add_argument("--select-only", action="store_true", help="skip inference; redo selection/tables")
args = ap.parse_args()

root = Path(args.root).resolve()
start_log(root, "acdc_prompting")
gpu_check()
cv_dir = find_cv_dir(root, args.cv_dir)
print(f"run folder: {cv_dir}")
ns = load_notebook_namespace(root, args.notebook, cv_dir)

LABELS, STRUCTURES = ns["LABELS"], ns["STRUCTURES"]
THR, BASE_M = ns["MEDSAM_THRESHOLD"], ns["ORACLE_MARGIN_1024"]
MARGINS = [int(x) for x in args.epi_margins.split(",")]
BACKENDS = [b for b in args.backends.split(",") if b]
SOURCES = [s for s in args.sources.split(",") if s]
SEEDS = list(ns["TRAIN_SEEDS"])
PATIENT_FOLD = {p.name: k for k, fold in enumerate(ns["CV_FOLDS"]) for p in fold}
GROUP = {p.name: ns["parse_info_cfg"](p).get("Group", "UNKNOWN") for p in ns["cv_patients_all"]}
OUT = out_dir(root, "acdc")
PDIR = out_dir(root, "acdc", "patients")
RUN_CFG = {"backends": BACKENDS, "sources": SOURCES, "epi_margins": MARGINS, "seeds": SEEDS,
           "threshold": THR, "base_margin": BASE_M, "config_fingerprint": ns.get("CONFIG_FINGERPRINT"),
           "nnunet_dir": args.nnunet_dir, "medsam2_ckpt": args.medsam2_ckpt,
           "medsam2_config": args.medsam2_config}
HD95_SKIP_PREFIX = ("gapd_raw_",)  # ablation-only maps: Dice/IoU only, to save time

if "nnunet" in SOURCES and not args.nnunet_dir:
    sys.exit("--nnunet-dir is required when 'nnunet' is in --sources (or drop it from --sources)")


def light_metrics(pred, true, s):
    c = LABELS[s]
    p, t = pred == c, true == c
    return {"dice": ns["binary_dice"](p, t), "iou": ns["binary_iou"](p, t), "hd95": np.nan,
            "hd95_valid": 0, "empty_fp": int(t.sum() == 0 and p.sum() > 0),
            "empty_fn": int(t.sum() > 0 and p.sum() == 0)}


def score(key_vols, gt_vols, spacing, strategy):
    """key_vols/gt_vols: role -> 3D label array. Returns patient-level metrics and clinical."""
    role_rows = {}
    for role in gt_vols:
        fn = light_metrics if strategy.startswith(HD95_SKIP_PREFIX) else \
            (lambda p, t, s: ns["volume_metrics"](p, t, s, spacing[role]))
        role_rows[role] = {s: fn(key_vols[role], gt_vols[role], s) for s in STRUCTURES}
    pl = ns["patient_level_from_role_rows"](role_rows)
    clin = ns["clinical_from_role_volumes"](
        {r: {"labels": key_vols[r], "spacing": spacing[r]} for r in gt_vols}) if len(gt_vols) == 2 else {}
    return pl, clin


def run_patient(pdir, backends, unets, nnu):
    name = pdir.name
    fold = PATIENT_FOLD[name]
    data = np.load(ns["PATHS"]["cache"] / f"{name}.npz", allow_pickle=True)
    images, labels = list(data["images"]), list(data["labels"])
    metas = json.loads(str(data["metas"]))
    acc, gt, spacing, role_z = {}, {}, {}, {}
    n_calls = n_unique = 0

    def push(key, role, sl):
        acc.setdefault(key, {}).setdefault(role, []).append(sl.astype(np.uint8))

    for img01, lab, m in zip(images, labels, metas):
        role, H, W = m["role"], m["H"], m["W"]
        z = role_z.get(role, 0)
        role_z[role] = z + 1
        gt.setdefault(role, []).append(lab.astype(np.uint8))
        spacing[role] = tuple(m["spacing"])
        srcs = {}
        if "oracle" in SOURCES:
            srcs[("oracle", -1)] = lab
        if "unet" in SOURCES:
            for sd in SEEDS:
                srcs[("unet", sd)] = unets.predict_slice(fold, sd, img01)
                push(("segmenter", "unet", sd, "segmenter"), role, srcs[("unet", sd)])
        if "nnunet" in SOURCES:
            vol = nnu.volume(f"{name}_{role}", fold)
            if vol.shape[:2] != lab.shape or vol.shape[2] <= z:
                sys.exit(f"nnU-Net prediction for {name}_{role} has shape {vol.shape}; expected "
                         f"{lab.shape} x >{z} slices - check that nnunet_prepare.py wrote the images")
            srcs[("nnunet", -1)] = vol[:, :, z]
            push(("segmenter", "nnunet", -1, "segmenter"), role, srcs[("nnunet", -1)])
        for be in backends:
            ctx = be.prepare(img01, f"{name}_{role}_{z}")
            memo = {}
            for (src, sd), sl in srcs.items():
                jobs = gapd_box_jobs(source_masks(sl), ns["box_with_margin"], MARGINS, BASE_M)
                probs = {}
                for k, box in jobs.items():
                    n_calls += 1
                    if box is None:
                        probs[k] = None
                        continue
                    bk = tuple(np.round(box, 3).tolist())
                    if bk not in memo:
                        memo[bk] = be.prob(ctx, box, (H, W))
                        n_unique += 1
                    probs[k] = memo[bk]
                for strat, lm in all_strategies(probs, (H, W), MARGINS, THR).items():
                    push((be.name, src, sd, strat), role, lm)

    gt_v = {r: np.stack(v, -1) for r, v in gt.items()}
    gt_clin = ns["clinical_from_role_volumes"]({r: {"labels": gt_v[r], "spacing": spacing[r]} for r in gt_v})
    rows = []
    for (be, src, sd, strat), per_role in acc.items():
        vols = {r: np.stack(v, -1) for r, v in per_role.items()}
        pl, clin = score(vols, gt_v, spacing, strat)
        for s in STRUCTURES:
            rows.append({"patient": name, "fold": fold, "group": GROUP[name], "backend": be,
                         "source": src, "seed": sd, "strategy": strat, "structure": s, **pl[s]})
        rows.append({"patient": name, "fold": fold, "group": GROUP[name], "backend": be, "source": src,
                     "seed": sd, "strategy": strat, "structure": "_clinical", **clin})
    return {"patient": name, "config": RUN_CFG, "rows": rows, "gt_clinical": gt_clin,
            "n_box_calls": n_calls, "n_model_calls": n_unique}


patients = list(ns["cv_patients_all"])
if args.limit:
    patients = patients[: args.limit]

if not args.select_only:
    from backends import build_backends
    from sources import NNUNetPredictions, UNetBank
    backends = build_backends(BACKENDS, ns, args.medsam2_ckpt, args.medsam2_config)
    unets = UNetBank(ns, cv_dir) if "unet" in SOURCES else None
    nnu = NNUNetPredictions(Path(args.nnunet_dir), "acdc") if "nnunet" in SOURCES else None
    t_all = time.time()
    for i, pdir in enumerate(patients, 1):
        jp = PDIR / f"{pdir.name}.json"
        if jp.exists() and json.loads(jp.read_text()).get("config") == RUN_CFG:
            continue
        t0 = time.time()
        res = run_patient(pdir, backends, unets, nnu)
        tmp = jp.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, default=float))
        tmp.replace(jp)
        el = time.time() - t0
        print(f"[{i}/{len(patients)}] {pdir.name}: {el:.0f}s, {res['n_model_calls']} model calls "
              f"({res['n_box_calls']} boxes); about {(time.time() - t_all) / i * (len(patients) - i) / 60:.0f} min left")

# ---------------------------------------------------------------- collect + margin selection
import pandas as pd  # noqa: E402

recs, gt_clin = [], {}
for pdir in patients:
    jp = PDIR / f"{pdir.name}.json"
    if not jp.exists():
        sys.exit(f"missing {jp}; run without --select-only first")
    res = json.loads(jp.read_text())
    if res.get("config") != RUN_CFG:
        sys.exit(f"{jp} was produced with a different configuration; delete it or match the arguments")
    recs.extend(res["rows"])
    gt_clin[res["patient"]] = res["gt_clinical"]
df = pd.DataFrame(recs)
df.to_csv(OUT / "acdc_patient_long.csv", index=False)
pd.DataFrame.from_dict(gt_clin, orient="index").rename_axis("patient").to_csv(OUT / "acdc_gt_clinical.csv")

seg = df[df.structure != "_clinical"]
selection = {"record": protocol_record(), "rule": "per backend: for each held-out fold k, the "
             "epicardial margin maximising the mean over RV, MYO and LV of patient-level Dice of gapd_m<m> with ORACLE boxes "
             "over the development patients (all folds except k); ties -> smaller margin. "
             "m_all uses all patients and is frozen for the M&Ms test.", "backends": {}}
sel_rows = []
for be in [b for b in BACKENDS]:
    o = seg[(seg.backend == be) & (seg.source == "oracle")
            & seg.strategy.str.match(r"^gapd_m\d+$")].copy()
    if o.empty:
        print(f"no oracle GAPD rows for {be}; skipping selection")
        continue
    o["m"] = o.strategy.str.replace("gapd_m", "").astype(int)
    # criterion: mean over RV, MYO and LV of the patient-level Dice, so a margin cannot buy
    # myocardium at the expense of the RV (which GAPD keeps outside the epicardial region)
    o = o.groupby(["patient", "fold", "m"]).dice.mean().reset_index()
    per_fold = {}
    for k in sorted(df.fold.unique()):
        dev = o[o.fold != k]
        per_fold[int(k)] = select_margin(dev.groupby("m").dice.mean().to_dict())
    m_all = select_margin(o.groupby("m").dice.mean().to_dict())
    selection["backends"][be] = {"per_fold": per_fold, "m_all": int(m_all),
                                 "dev_curve_all": o.groupby("m").dice.mean().round(4).to_dict()}
    print(f"{be}: selected epicardial margin per held-out fold {per_fold}; m_all = {m_all}")
    # rows for the pre-specified method: gapd_selected = gapd_m<m*(fold)> for every source
    b = df[(df.backend == be) & df.strategy.str.match(r"^gapd_m\d+$")].copy()
    b["m"] = b.strategy.str.replace("gapd_m", "").astype(int)
    b = b[b.apply(lambda r: r["m"] == per_fold[int(r["fold"])], axis=1)].drop(columns="m")
    b["strategy"] = "gapd_selected"
    sel_rows.append(b)
    # matching ablation without clean-up, at the same selected margin
    r_ = df[(df.backend == be) & df.strategy.str.match(r"^gapd_raw_m\d+$")].copy()
    r_["m"] = r_.strategy.str.replace("gapd_raw_m", "").astype(int)
    r_ = r_[r_.apply(lambda r: r["m"] == per_fold[int(r["fold"])], axis=1)].drop(columns="m")
    r_["strategy"] = "gapd_raw_selected"
    sel_rows.append(r_)

(OUT / "margin_selection.json").write_text(json.dumps(selection, indent=2))
full = pd.concat([df] + sel_rows, ignore_index=True)
full.to_csv(OUT / "acdc_patient_long_with_selected.csv", index=False)

# seed-averaged patient values (the paper's estimand), then cohort summary with bootstrap CIs
seg = full[full.structure != "_clinical"]
pat = (seg.groupby(["backend", "source", "strategy", "structure", "patient", "group"], dropna=False)
       [["dice", "iou", "hd95"]].mean().reset_index())
pat.to_csv(OUT / "acdc_patient_seedavg.csv", index=False)
summ = []
for keys, g in pat.groupby(["backend", "source", "strategy", "structure"]):
    for metric in ("dice", "iou", "hd95"):
        mean, lo, hi = bootstrap_ci(g[metric].values)
        summ.append(dict(zip(["backend", "source", "strategy", "structure"], keys),
                         metric=metric, n=int(g[metric].notna().sum()), mean=mean, ci_lo=lo, ci_hi=hi))
pd.DataFrame(summ).to_csv(OUT / "acdc_summary.csv", index=False)
print(f"\nwrote {OUT / 'acdc_summary.csv'} and the per-patient tables; confirmatory tests: stats_v3.py")
