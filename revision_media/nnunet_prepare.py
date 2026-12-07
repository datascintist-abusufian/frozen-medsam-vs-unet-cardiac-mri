r"""nnU-Net v2 baseline on exactly the paper's patient-level folds.

  python revision_media\nnunet_prepare.py acdc     # write nnUNet_raw/Dataset201_ACDC100
  nnUNetv2_plan_and_preprocess -d 201 -c 2d --verify_dataset_integrity
  python revision_media\nnunet_prepare.py splits   # write splits_final.json = the paper's 5 folds
  0..4 | % { nnUNetv2_train 201 2d $_ -tr nnUNetTrainer_250epochs }

Cases are <patient>_<ED|ES> (ED and ES of a patient always share a fold). nnU-Net then writes
each fold's held-out predictions, made with the final checkpoint, to
$env:nnUNet_results\Dataset201_ACDC100\nnUNetTrainer_250epochs__nnUNetPlans__2d\fold_k\validation,
which run_acdc_prompting.py and evaluate_label_volumes.py read directly. Its 'validation' split
is our held-out test fold; nnU-Net does not select a checkpoint on it.

Images are written from the original ACDC NIfTI arrays with their own affine, so predictions
come back on the same voxel grid as the notebook's cache (checked again when they are read).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

DATASET_ID, DATASET_NAME = 201, "Dataset201_ACDC100"
LABELS = {"background": 0, "RV": 1, "MYO": 2, "LV": 3}


def env_dir(var: str) -> Path:
    v = os.environ.get(var)
    if not v:
        sys.exit(f"Set ${var} first, e.g.  $env:{var} = 'E:\\Foundation Model\\nnunet\\{var}'")
    p = Path(v)
    p.mkdir(parents=True, exist_ok=True)
    return p


def find_acdc(root: Path) -> Path:
    for base in (root / "data" / "raw", root / "database", root):
        if not base.exists():
            continue
        for cand in base.rglob("training"):
            if (cand.parent / "testing").exists() and (cand / "patient001").exists():
                return cand
    sys.exit("ACDC 'training' folder (with patient001...patient100) not found under data/raw or database/")


def info_cfg(pdir: Path) -> dict:
    out = {}
    for line in (pdir / "Info.cfg").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def cmd_acdc(root: Path):
    import nibabel as nib
    train = find_acdc(root)
    out = env_dir("nnUNet_raw") / DATASET_NAME
    (out / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out / "labelsTr").mkdir(parents=True, exist_ok=True)
    n = 0
    for i in range(1, 101):
        pdir = train / f"patient{i:03d}"
        info = info_cfg(pdir)
        for role in ("ED", "ES"):
            stem = f"{pdir.name}_frame{int(float(info[role])):02d}"
            img, gt = nib.load(str(pdir / f"{stem}.nii")), nib.load(str(pdir / f"{stem}_gt.nii"))
            case = f"{pdir.name}_{role}"
            nib.save(nib.Nifti1Image(np.asarray(img.dataobj).astype(np.float32), img.affine, img.header),
                     str(out / "imagesTr" / f"{case}_0000.nii.gz"))
            lab = np.asarray(gt.dataobj).astype(np.uint8)
            assert set(np.unique(lab)) <= set(LABELS.values()), case
            hdr = gt.header.copy()
            hdr.set_data_dtype(np.uint8)
            nib.save(nib.Nifti1Image(lab, gt.affine, hdr), str(out / "labelsTr" / f"{case}.nii.gz"))
            n += 1
    (out / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "MRI"}, "labels": LABELS, "numTraining": n, "file_ending": ".nii.gz",
        "name": "ACDC100", "description": "ACDC labelled patients 001-100, ED and ES frames; "
        "folds fixed by the paper's folds.json", "reference": "Bernard et al. 2018, IEEE TMI"}, indent=2))
    print(f"wrote {n} cases to {out}")


def cmd_splits(root: Path, cv_dir: str | None):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import find_cv_dir
    folds_json = find_cv_dir(root, cv_dir) / "folds.json"
    if not folds_json.exists():
        sys.exit(f"{folds_json} not found; pass --cv-dir")
    folds = json.loads(folds_json.read_text())["folds"]
    assert len(folds) == 5 and sum(len(f) for f in folds) == 100
    cases = lambda pts: [f"{p}_{r}" for p in pts for r in ("ED", "ES")]  # noqa: E731
    splits = [{"train": sorted(cases([p for j, f in enumerate(folds) if j != k for p in f])),
               "val": sorted(cases(folds[k]))} for k in range(5)]
    pre = env_dir("nnUNet_preprocessed") / DATASET_NAME
    if not pre.exists():
        sys.exit(f"{pre} does not exist yet: run nnUNetv2_plan_and_preprocess -d {DATASET_ID} -c 2d first")
    (pre / "splits_final.json").write_text(json.dumps(splits, indent=2))
    print(f"wrote {pre / 'splits_final.json'} from {folds_json} (fold sizes "
          f"{[len(s['val']) for s in splits]} cases)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["acdc", "splits"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--cv-dir", default=None)
    a = ap.parse_args()
    r = Path(a.root).resolve()
    cmd_acdc(r) if a.command == "acdc" else cmd_splits(r, a.cv_dir)
