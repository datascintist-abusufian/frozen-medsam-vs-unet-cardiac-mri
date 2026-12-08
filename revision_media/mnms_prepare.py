r"""Prepare the M&Ms-1 challenge data (Campello et al., 2021) as an external test set.

Nothing trained in this study ever sees M&Ms: it is used only for testing, after the GAPD
margin has been frozen on ACDC (PROTOCOL_v3.md). Every labelled subject is used (training-
labelled, validation and testing subsets), with vendor and centre kept for breakdowns.

What it does, per subject:
  * reads <code>_sa.nii.gz and <code>_sa_gt.nii.gz (4D) and the ED/ES frame indices from the
    dataset-information CSV;
  * remaps labels to the ACDC convention used throughout the paper (M&Ms: 1 LV, 2 MYO, 3 RV ->
    ACDC: 1 RV, 2 MYO, 3 LV) and checks the result geometrically: the LV must be the structure
    enclosed by the myocardium. If the check fails it stops instead of silently scoring swapped
    labels (pass --label-map to override);
  * normalises every slice exactly as the paper (1st-99th percentile clip, rescale to [0, 1]) and
    writes a cache in the notebook's own format, outputs/revision_media/mnms/cache/<code>.npz;
  * writes the ED/ES 3D images for nnUNetv2_predict (outputs/revision_media/mnms/nnunet_imagesTs);
  * compares in-plane orientation with ACDC (direction from LV to RV centroid) and writes a QC
    montage, because a flipped or transposed external set would produce an artificial failure.

PowerShell:
    python revision_media\mnms_prepare.py --mnms-dir "E:\data\MnM\OpenDataset" `
        --info-csv "E:\data\MnM\OpenDataset\211230_M&Ms_Dataset_information_diagnosis_opendataset.csv"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import out_dir, start_log  # noqa: E402

ACDC = {"RV": 1, "MYO": 2, "LV": 3}
DEFAULT_MAP = {0: 0, 1: 3, 2: 2, 3: 1}   # M&Ms LV=1, MYO=2, RV=3 -> ACDC


def normalize_slice(sl: np.ndarray) -> np.ndarray:  # identical to notebook Section 5
    lo, hi = np.percentile(sl, 1), np.percentile(sl, 99)
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((sl - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def find_col(df, *patterns, required=True):
    for p in patterns:
        for c in df.columns:
            if re.fullmatch(p, str(c).strip(), flags=re.I):
                return c
    if required:
        sys.exit(f"info CSV: no column matching {patterns}; columns are {list(df.columns)}")
    return None


def enclosure_score(lab2d: np.ndarray, code: int) -> float:
    """Share of the structure's outer boundary that touches myocardium."""
    m = lab2d == code
    if m.sum() < 20:
        return np.nan
    ring = ndi.binary_dilation(m) & ~m
    return float((lab2d[ring] == ACDC["MYO"]).mean())


def lv_to_rv_direction(lab3d: np.ndarray):
    vs = []
    for z in range(lab3d.shape[2]):
        sl = lab3d[:, :, z]
        if (sl == ACDC["LV"]).sum() > 30 and (sl == ACDC["RV"]).sum() > 30:
            d = np.array(ndi.center_of_mass(sl == ACDC["RV"])) - np.array(ndi.center_of_mass(sl == ACDC["LV"]))
            vs.append(d / (np.linalg.norm(d) + 1e-9))
    return np.mean(vs, axis=0) if vs else None


def acdc_reference_direction(root: Path):
    import nibabel as nib
    cands = [p for base in (root / "data" / "raw", root / "database") if base.exists()
             for p in base.rglob("patient0*") if p.is_dir()]
    vs = []
    for pdir in sorted(cands)[:20]:
        gts = sorted(pdir.glob("*_gt.nii*"))
        if gts:
            d = lv_to_rv_direction(np.asarray(nib.load(str(gts[0])).dataobj).astype(np.uint8))
            if d is not None:
                vs.append(d)
    return np.mean(vs, axis=0) if vs else None


def main():
    import nibabel as nib
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--mnms-dir", required=True, help="folder that contains Training/, Validation/, Testing/")
    ap.add_argument("--info-csv", required=True)
    ap.add_argument("--label-map", default=None, help='override, e.g. "1:3,2:2,3:1"')
    ap.add_argument("--orient", choices=["none", "transpose", "flipx", "flipy"], default="none",
                    help="in-plane harmonisation applied to every M&Ms slice (only if the QC says so)")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    start_log(root, "mnms_prepare")
    lmap = DEFAULT_MAP if not a.label_map else {0: 0, **{int(k): int(v) for k, v in
                                                      (kv.split(":") for kv in a.label_map.split(","))}}
    info = pd.read_csv(a.info_csv)
    c_code = find_col(info, r"external.?code", r"code", r"subject")
    c_vendor = find_col(info, r"vendor", r"vendorname")
    c_vname = find_col(info, r"vendorname", r"vendor.?name", required=False)
    c_centre = find_col(info, r"centre", r"center")
    c_ed, c_es = find_col(info, r"ed"), find_col(info, r"es")
    c_path = find_col(info, r"patholog(y|ies)", r"diagnosis", required=False)

    base = Path(a.mnms_dir)
    subj_dirs = {p.parent.name: p.parent for p in base.rglob("*_sa_gt.nii.gz") if "unlabeled" not in [x.lower() for x in p.parts]}
    print(f"{len(subj_dirs)} labelled subjects found under {base}")
    cache = out_dir(root, "mnms", "cache")
    nnu = out_dir(root, "mnms", "nnunet_imagesTs")
    rows, enc_lv, enc_rv, dirs = [], [], [], []
    n_fallback = 0

    def orient(a2):
        return {"none": a2, "transpose": a2.T, "flipx": a2[::-1, :], "flipy": a2[:, ::-1]}[a.orient]

    for _, r in info.iterrows():
        code = str(r[c_code]).strip()
        if code not in subj_dirs:
            continue
        d = subj_dirs[code]
        img4 = nib.load(str(d / f"{code}_sa.nii.gz"))
        gt4 = nib.load(str(d / f"{code}_sa_gt.nii.gz"))
        I, G = np.asarray(img4.dataobj), np.asarray(gt4.dataobj)
        sx, sy, sz = [float(v) for v in img4.header.get_zooms()[:3]]
        if a.orient == "transpose":
            sx, sy = sy, sx
        images, labels, metas, vols = [], [], [], {}
        # ED/ES: CSV indices unless the ground truth is empty there (part of vendor C); then the two
        # labelled frames, ED = larger LV volume. Reported as frame_source in mnms_subjects.csv.
        t_ed, t_es, fsrc = int(r[c_ed]), int(r[c_es]), "csv"
        if not (G[..., t_ed].any() and G[..., t_es].any()):
            fr = [t for t in range(G.shape[-1]) if G[..., t].any()]
            lv_raw = [k for k, v in lmap.items() if v == ACDC["LV"]][0]
            if len(fr) != 2:
                print(f"  {code}: CSV frames ({t_ed}, {t_es}) unlabelled and {len(fr)} labelled frames found; subject skipped")
                continue
            lv = {t: int((G[..., t] == lv_raw).sum()) for t in fr}
            t_ed, t_es = max(fr, key=lv.get), min(fr, key=lv.get)
            fsrc = "gt"
            n_fallback += 1
            print(f"  {code}: CSV frames ({int(r[c_ed])}, {int(r[c_es])}) unlabelled; using labelled frames ED={t_ed}, ES={t_es}")
        for role, t in (("ED", t_ed), ("ES", t_es)):
            vol = I[..., t].astype(np.float32)
            lab = np.vectorize(lambda v: lmap.get(int(v), 0), otypes=[np.uint8])(G[..., t])
            if lab.max() == 0:
                print(f"  {code} {role}: empty ground truth at frame {t}; subject skipped")
                images = None
                break
            vols[role] = (vol, lab)
            for z in range(vol.shape[2]):
                im2, lb2 = orient(vol[:, :, z]), orient(lab[:, :, z])
                images.append(normalize_slice(im2))
                labels.append(lb2)
                metas.append({"patient": code, "group": str(r[c_path]) if c_path else "NA", "role": role,
                              "z": z, "spacing": (sx, sy, sz), "H": im2.shape[0], "W": im2.shape[1]})
                enc_lv.append(enclosure_score(lb2, ACDC["LV"]))
                enc_rv.append(enclosure_score(lb2, ACDC["RV"]))
        if images is None:
            continue
        dvec = lv_to_rv_direction(np.stack([orient(vols["ED"][1][:, :, z]) for z in range(vols["ED"][1].shape[2])], -1))
        if dvec is not None:
            dirs.append(dvec)
        np.savez_compressed(cache / f"{code}.npz", images=np.array(images, dtype=object),
                            labels=np.array(labels, dtype=object), metas=np.array(json.dumps(metas)))
        for role, (vol, lab) in vols.items():
            v3 = np.stack([orient(vol[:, :, z]) for z in range(vol.shape[2])], -1)
            aff = np.diag([sx, sy, sz, 1.0])  # clean affine: some M&Ms headers are non-orthonormal (SimpleITK refuses them)
            nib.save(nib.Nifti1Image(v3.astype(np.float32), aff), str(nnu / f"{code}_{role}_0000.nii.gz"))
        rows.append({"subject": code, "vendor": r[c_vendor], "vendor_name": r[c_vname] if c_vname else "",
                     "centre": r[c_centre], "pathology": r[c_path] if c_path else "", "ED": t_ed,
                     "ES": t_es, "frame_source": fsrc, "n_slices": vols["ED"][0].shape[2],
                     "spacing_xyz": f"{sx:.3f},{sy:.3f},{sz:.3f}", "subset": d.parent.name})

    meta = pd.DataFrame(rows)
    mdir = out_dir(root, "mnms")
    meta.to_csv(mdir / "mnms_subjects.csv", index=False)
    lv_s, rv_s = np.nanmean(enc_lv), np.nanmean(enc_rv)
    print(f"label check: share of boundary touching MYO  LV={lv_s:.2f}  RV={rv_s:.2f}")
    if not (lv_s > 0.6 and lv_s > rv_s + 0.2):
        sys.exit("Label check FAILED: after remapping, 'LV' is not the structure enclosed by the "
                 "myocardium. Inspect one subject and pass the right --label-map.")
    ref = acdc_reference_direction(root)
    mm = np.mean(dirs, axis=0) if dirs else None
    qc = {"n_subjects": len(meta), "label_map": lmap, "enclosure_LV": lv_s, "enclosure_RV": rv_s,
          "orient": a.orient, "lv_to_rv_dir_acdc": None if ref is None else ref.tolist(),
          "lv_to_rv_dir_mnms": None if mm is None else mm.tolist()}
    if ref is not None and mm is not None:
        cos = float(np.dot(ref, mm) / (np.linalg.norm(ref) * np.linalg.norm(mm) + 1e-9))
        qc["orientation_cosine"] = cos
        print(f"in-plane orientation vs ACDC (cosine of LV->RV direction): {cos:+.2f}")
        if cos < 0.7:
            print("WARNING: M&Ms in-plane orientation differs from ACDC. Look at the QC montage and "
                  "rerun with --orient transpose / flipx / flipy until the cosine is close to +1; "
                  "report the harmonisation in the paper.")
    (mdir / "mnms_prepare_qc.json").write_text(json.dumps(qc, indent=2, default=float))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pick = meta.groupby("vendor").head(2).subject.tolist()[:8]
        fig, axs = plt.subplots(2, max(1, len(pick)), figsize=(2.2 * max(1, len(pick)), 4.6), squeeze=False)
        for j, code in enumerate(pick):
            dd = np.load(cache / f"{code}.npz", allow_pickle=True)
            ms = json.loads(str(dd["metas"]))
            ed = [i for i, m_ in enumerate(ms) if m_["role"] == "ED"]
            k = ed[len(ed) // 2]
            axs[0, j].imshow(np.asarray(dd["images"][k], np.float32), cmap="gray")
            axs[1, j].imshow(np.asarray(dd["labels"][k], np.uint8), vmin=0, vmax=3, cmap="viridis")
            axs[0, j].set_title(f"{code}\nvendor {meta.set_index('subject').vendor[code]}", fontsize=7)
            for ax in axs[:, j]:
                ax.axis("off")
        fig.suptitle("M&Ms QC: mid ED slice; labels RV=1 MYO=2 LV=3 (ACDC convention)", fontsize=8)
        fig.savefig(mdir / "mnms_qc_montage.png", dpi=150, bbox_inches="tight")
    except Exception as e:  # QC figure is a convenience
        print(f"(QC montage not written: {e})")
    print(f"prepared {len(meta)} subjects; vendors {meta.vendor.value_counts().to_dict()}")
    print(f"ED/ES taken from the labelled ground-truth frames: {n_fallback} subjects")


if __name__ == "__main__":
    main()
