r"""Check that the Kaggle mirror used in the paper holds the same ACDC data as the official
release, for every ED/ES image and mask of patients 001-100.

Files are compared by their voxel arrays, voxel spacing and affine, not by file bytes, because
the official release may be gzipped (.nii.gz) where the mirror is not (.nii). If everything
matches, the paper can state that the data are identical to the official distribution and drop
the provenance caveat.

    python revision_media\acdc_verify_official.py --mirror data\raw\database `
        --official "E:\data\ACDC_official\database"
"""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def frames(train: Path):
    out = {}
    for i in range(1, 101):
        pdir = train / f"patient{i:03d}"
        info = dict(l.split(":", 1) for l in (pdir / "Info.cfg").read_text().splitlines() if ":" in l)
        for role in ("ED", "ES"):
            stem = f"{pdir.name}_frame{int(float(info[role].strip())):02d}"
            for kind, suffix in (("img", ""), ("gt", "_gt")):
                hit = [p for ext in (".nii", ".nii.gz") for p in [pdir / f"{stem}{suffix}{ext}"] if p.exists()]
                out[f"{stem}{suffix}"] = hit[0] if hit else None
    return out


def digest(p: Path) -> str:
    im = nib.load(str(p))
    h = hashlib.sha256(np.ascontiguousarray(np.asarray(im.dataobj)).tobytes())
    h.update(np.round(np.asarray(im.header.get_zooms()[:3], float), 5).tobytes())
    h.update(np.round(im.affine, 4).tobytes())
    return h.hexdigest()


def training_dir(base: Path) -> Path:
    if (base / "patient001").exists():
        return base
    return next(p for p in base.rglob("training") if (p / "patient001").exists())


ap = argparse.ArgumentParser()
ap.add_argument("--mirror", required=True, help="the Kaggle-mirror ACDC folder used in the paper")
ap.add_argument("--official", required=True, help="the official ACDC folder")
ap.add_argument("--root", default=".")
a = ap.parse_args()
fm, fo = frames(training_dir(Path(a.mirror))), frames(training_dir(Path(a.official)))
same, diff, missing = 0, [], []
for k, pm in sorted(fm.items()):
    po = fo.get(k)
    if pm is None or po is None:
        missing.append(k)
    elif digest(pm) == digest(po):
        same += 1
    else:
        diff.append(k)
print(f"identical: {same}/{len(fm)}   different: {len(diff)}   missing: {len(missing)}")
for r in diff[:20]:
    print("  differs:", r)
for r in missing[:20]:
    print("  missing:", r)
out = Path(a.root).resolve() / "outputs" / "revision_media"
out.mkdir(parents=True, exist_ok=True)
(out / "acdc_official_vs_mirror.json").write_text(json.dumps(
    {"identical": same, "different": diff, "missing": missing, "n": len(fm)}, indent=2))
