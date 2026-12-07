r"""External test on M&Ms-1 (multi-vendor, multi-centre): every model trained or tuned on ACDC,
applied unchanged.

Methods per subject (all on the same slices, scored with the paper's metric functions):
  * U-Net: each of the 15 ACDC fold x seed U-Nets; the subject's value is the mean over the 15
    (the external analogue of the paper's seed averaging);
  * nnU-Net: each of the 5 ACDC fold models (nnUNetv2_predict -f k), mean over the 5;
  * MedSAM and MedSAM2, frozen, with boxes from ground truth (oracle), from each U-Net, and from
    each nnU-Net fold model, composed with paper_argmax, hierarchy, and GAPD at the margin frozen
    on ACDC (margin_selection.json, m_all per backend) -- with and without clean-up.

Run run_acdc_prompting.py first (it writes margin_selection.json), commit PROTOCOL_v3.md, then:
    python revision_media\run_mnms_external.py --backends medsam,medsam2 `
        --medsam2-ckpt checkpoints\MedSAM2_latest.pt `
        --nnunet-mnms-dir outputs\revision_media\mnms\nnunet_pred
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
import pandas as pd  # noqa: E402

from common import (find_cv_dir, gpu_check, load_notebook_namespace, out_dir,  # noqa: E402
                    protocol_record, start_log)
from gapd import compose_argmax, compose_gapd, compose_hierarchy, source_masks  # noqa: E402
from stats_core import bootstrap_ci  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--notebook", default=None)
ap.add_argument("--cv-dir", default=None)
ap.add_argument("--backends", default="medsam,medsam2")
ap.add_argument("--medsam2-ckpt", default=None)
ap.add_argument("--medsam2-config", default="configs/sam2.1_hiera_t512.yaml")
ap.add_argument("--sources", default="oracle,unet,nnunet")
ap.add_argument("--nnunet-mnms-dir", default=None, help="folder with fold_0..fold_4 nnUNetv2_predict outputs")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

root = Path(args.root).resolve()
start_log(root, "mnms_external")
gpu_check()
cv_dir = find_cv_dir(root, args.cv_dir)
ns = load_notebook_namespace(root, args.notebook, cv_dir)
LABELS, STRUCTURES = ns["LABELS"], ns["STRUCTURES"]
THR, BASE_M = ns["MEDSAM_THRESHOLD"], ns["ORACLE_MARGIN_1024"]
BACKENDS = [b for b in args.backends.split(",") if b]
SOURCES = [s for s in args.sources.split(",") if s]
FOLDS, SEEDS = list(range(ns["N_FOLDS"])), list(ns["TRAIN_SEEDS"])

sel_path = out_dir(root, "acdc") / "margin_selection.json"
if BACKENDS and not sel_path.exists():
    sys.exit(f"{sel_path} not found: run run_acdc_prompting.py first (it freezes the GAPD margin)")
SEL = json.loads(sel_path.read_text()) if sel_path.exists() else {"backends": {}}
M_FIXED = {}
for b in BACKENDS:
    if b not in SEL["backends"]:
        sys.exit(f"no frozen margin for backend {b} in {sel_path}")
    M_FIXED[b] = int(SEL["backends"][b]["m_all"])
print(f"GAPD epicardial margin frozen on ACDC: {M_FIXED}")

MDIR = out_dir(root, "mnms")
SUBJ = pd.read_csv(MDIR / "mnms_subjects.csv")
if args.limit:
    SUBJ = SUBJ.head(args.limit)
CACHE = MDIR / "cache"
PDIR = out_dir(root, "mnms", "subjects")
RUN_CFG = {"backends": BACKENDS, "sources": SOURCES, "m_fixed": M_FIXED, "threshold": THR,
           "base_margin": BASE_M, "nnunet_mnms_dir": args.nnunet_mnms_dir,
           "medsam2_ckpt": args.medsam2_ckpt, "config_fingerprint": ns.get("CONFIG_FINGERPRINT")}
if "nnunet" in SOURCES and not args.nnunet_mnms_dir:
    sys.exit("--nnunet-mnms-dir is required when 'nnunet' is in --sources")

from backends import build_backends  # noqa: E402
from sources import NNUNetPredictions, UNetBank  # noqa: E402

backends = build_backends(BACKENDS, ns, args.medsam2_ckpt, args.medsam2_config, medsam_disk_cache=False)
unets = UNetBank(ns, cv_dir)
nnu = NNUNetPredictions(Path(args.nnunet_mnms_dir), "mnms") if "nnunet" in SOURCES else None


def run_subject(code):
    d = np.load(CACHE / f"{code}.npz", allow_pickle=True)
    images, labels = list(d["images"]), list(d["labels"])
    metas = json.loads(str(d["metas"]))
    acc, gt, spacing, role_z = {}, {}, {}, {}

    def push(key, role, sl):
        acc.setdefault(key, {}).setdefault(role, []).append(sl.astype(np.uint8))

    for img01, lab, m in zip(images, labels, metas):
        role, H, W = m["role"], m["H"], m["W"]
        z = role_z.get(role, 0)
        role_z[role] = z + 1
        gt.setdefault(role, []).append(np.asarray(lab, np.uint8))
        spacing[role] = tuple(m["spacing"])
        srcs = {}
        if "oracle" in SOURCES:
            srcs[("oracle", "-")] = lab
        if "unet" in SOURCES:
            for f in FOLDS:
                for sd in SEEDS:
                    p = unets.predict_slice(f, sd, img01)
                    srcs[("unet", f"{f}-{sd}")] = p
                    push(("segmenter", "unet", f"{f}-{sd}", "segmenter"), role, p)
        if "nnunet" in SOURCES:
            for f in FOLDS:
                vol = nnu.volume(f"{code}_{role}", f)
                if vol.shape[:2] != np.shape(lab) or vol.shape[2] <= z:
                    sys.exit(f"nnU-Net M&Ms prediction {code}_{role} fold {f}: shape {vol.shape} "
                             f"does not match the cache slice {np.shape(lab)}")
                p = vol[:, :, z]
                srcs[("nnunet", str(f))] = p
                push(("segmenter", "nnunet", str(f), "segmenter"), role, p)
        for be in backends:
            ctx = be.prepare(img01, None)
            memo = {}
            mf = M_FIXED[be.name]
            for (src, mid), sl in srcs.items():
                sm = source_masks(sl)
                boxes = {k: ns["box_with_margin"](sm[k].astype(np.uint8), BASE_M) for k in ("RV", "MYO", "LV")}
                boxes["LVg"] = ns["box_with_margin"](sm["LVg"].astype(np.uint8), BASE_M)
                boxes["EPI"] = ns["box_with_margin"](sm["EPI"].astype(np.uint8), mf)
                pr = {}
                for k, box in boxes.items():
                    if box is None:
                        pr[k] = None
                        continue
                    bk = tuple(np.round(box, 3).tolist())
                    if bk not in memo:
                        memo[bk] = be.prob(ctx, box, (H, W))
                    pr[k] = memo[bk]
                sh = (H, W)
                push((be.name, src, mid, "paper_argmax"), role, compose_argmax(pr["RV"], pr["MYO"], pr["LV"], sh, THR))
                push((be.name, src, mid, "hierarchy"), role, compose_hierarchy(pr["RV"], pr["MYO"], pr["LV"], sh, THR))
                push((be.name, src, mid, "gapd_raw_fixed"), role, compose_gapd(pr["RV"], pr["EPI"], pr["LVg"], sh, THR, cleanup=False))
                push((be.name, src, mid, "gapd_fixed"), role, compose_gapd(pr["RV"], pr["EPI"], pr["LVg"], sh, THR, cleanup=True))

    gt_v = {r: np.stack(v, -1) for r, v in gt.items()}
    rows = []
    for (be, src, mid, strat), per_role in acc.items():
        vols = {r: np.stack(v, -1) for r, v in per_role.items()}
        role_rows = {r: {s: ns["volume_metrics"](vols[r], gt_v[r], s, spacing[r]) for s in STRUCTURES}
                     for r in gt_v}
        pl = ns["patient_level_from_role_rows"](role_rows)
        clin = ns["clinical_from_role_volumes"]({r: {"labels": vols[r], "spacing": spacing[r]} for r in gt_v})
        for s in STRUCTURES:
            rows.append({"subject": code, "backend": be, "source": src, "model": mid, "strategy": strat,
                         "structure": s, **pl[s]})
        rows.append({"subject": code, "backend": be, "source": src, "model": mid, "strategy": strat,
                     "structure": "_clinical", **clin})
    gt_clin = ns["clinical_from_role_volumes"]({r: {"labels": gt_v[r], "spacing": spacing[r]} for r in gt_v})
    return {"subject": code, "config": RUN_CFG, "rows": rows, "gt_clinical": gt_clin}


t_all = time.time()
codes = SUBJ.subject.astype(str).tolist()
for i, code in enumerate(codes, 1):
    jp = PDIR / f"{code}.json"
    if jp.exists() and json.loads(jp.read_text()).get("config") == RUN_CFG:
        continue
    t0 = time.time()
    res = run_subject(code)
    tmp = jp.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, default=float))
    tmp.replace(jp)
    print(f"[{i}/{len(codes)}] {code}: {time.time() - t0:.0f}s; about "
          f"{(time.time() - t_all) / i * (len(codes) - i) / 60:.0f} min left")

recs, gtc = [], {}
for code in codes:
    res = json.loads((PDIR / f"{code}.json").read_text())
    recs.extend(res["rows"])
    gtc[code] = res["gt_clinical"]
df = pd.DataFrame(recs).merge(SUBJ[["subject", "vendor", "centre"]].astype({"subject": str}), on="subject")
df.to_csv(MDIR / "mnms_subject_long.csv", index=False)
pd.DataFrame.from_dict(gtc, orient="index").rename_axis("subject").to_csv(MDIR / "mnms_gt_clinical.csv")

seg = df[df.structure != "_clinical"]
subj = (seg.groupby(["backend", "source", "strategy", "structure", "subject", "vendor", "centre"])
        [["dice", "iou", "hd95"]].mean().reset_index())   # mean over the 15 U-Nets / 5 nnU-Nets
subj.to_csv(MDIR / "mnms_subject_avg.csv", index=False)
summ = []
for (be, src, st, s), g in subj.groupby(["backend", "source", "strategy", "structure"]):
    for scope, gg in [("all", g)] + [(f"vendor {v}", x) for v, x in g.groupby("vendor")]:
        for metric in ("dice", "hd95"):
            mean, lo, hi = bootstrap_ci(gg[metric].values)
            summ.append({"backend": be, "source": src, "strategy": st, "structure": s, "scope": scope,
                         "metric": metric, "n": int(gg[metric].notna().sum()), "mean": mean,
                         "ci_lo": lo, "ci_hi": hi})
pd.DataFrame(summ).to_csv(MDIR / "mnms_summary.csv", index=False)
(MDIR / "mnms_run_record.json").write_text(json.dumps({**protocol_record(), **RUN_CFG}, indent=2, default=str))
print(f"wrote {MDIR / 'mnms_summary.csv'}; confirmatory tests: stats_v3.py")
