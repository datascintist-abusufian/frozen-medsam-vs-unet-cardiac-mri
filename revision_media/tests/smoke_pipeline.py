"""End-to-end smoke test of run_acdc_prompting.py + stats_v3.py on a synthetic 10-patient
'ACDC' with mocked models (no GPU, no data, no checkpoints). It runs the notebook's real
Section 1, 6 and 7 code for the metrics, boxes and U-Net definitions.

    python revision_media/tests/smoke_pipeline.py
"""
import json
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REV = Path(__file__).resolve().parents[1]
REPO = REV.parent
sys.path.insert(0, str(REV))
import backends as backends_mod  # noqa: E402
import common  # noqa: E402
import sources as sources_mod  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="gapd_smoke_"))
H = W = 80
RNG = np.random.default_rng(0)


def disc(cy, cx, r):
    yy, xx = np.ogrid[:H, :W]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2


def make_slice(scale):
    lab = np.zeros((H, W), np.uint8)
    cy, cx = 40 + RNG.integers(-3, 4), 46 + RNG.integers(-3, 4)
    ro, ri = 15 * scale, 9 * scale
    lab[disc(cy, cx - 22 * scale, 12 * scale) & ~disc(cy, cx, ro + 2)] = 1
    lab[disc(cy, cx, ro)] = 2
    lab[disc(cy, cx, ri)] = 3
    img = np.choose(lab, [0.1, 0.7, 0.3, 0.9]).astype(np.float32) + RNG.normal(0, 0.02, lab.shape).astype(np.float32)
    return np.clip(img, 0, 1), lab


# ---- build the notebook namespace from the real notebook cells
nb = json.loads((REPO / "cardiac_mri_segmentation.ipynb").read_text())
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
import os  # noqa: E402
os.chdir(tmp)
ns = {"__name__": "__main__"}
exec(compile(common._clean(code[0]), "sec1", "exec"), ns)              # Section 1 config
exec(compile(common._clean(code[5]), "sec6", "exec"), ns)              # Section 6 MedSAM/metrics
exec(compile(common._clean(code[6]), "sec7", "exec"), ns)              # Section 7 U-Net defs
ns["DEVICE"] = __import__("torch").device("cpu")

patients = []
for i in range(1, 11):
    p = tmp / "fake" / f"patient{i:03d}"
    p.mkdir(parents=True)
    images, labels, metas = [], [], []
    for role in ("ED", "ES"):
        for z in range(5):
            img, lab = make_slice((1.0 if role == "ED" else 0.8) * (1 - 0.08 * abs(z - 2)))
            images.append(img)
            labels.append(lab)
            metas.append({"patient": p.name, "group": "NOR", "role": role, "z": z,
                          "spacing": (1.5, 1.5, 10.0), "H": H, "W": W})
    np.savez_compressed(ns["PATHS"]["cache"] / f"{p.name}.npz", images=np.array(images, dtype=object),
                        labels=np.array(labels, dtype=object), metas=np.array(json.dumps(metas)))
    patients.append(p)
ns["cv_patients_all"] = patients
ns["CV_FOLDS"] = [patients[2 * k:2 * k + 2] for k in range(5)]
ns["parse_info_cfg"] = lambda p: {"Group": "NOR"}
ns["CONFIG_FINGERPRINT"] = "smoke"


class DiscModel:
    """Box -> inscribed ellipse: the filled-disc behaviour seen for the myocardium prompt."""
    def __init__(self, name):
        self.name = name

    def prepare(self, img01, key):
        return None

    def prob(self, ctx, box, hw):
        if box is None:
            return None
        h, w = hw
        x0, y0, x1, y1 = np.asarray(box) * np.array([w, h, w, h]) / 1024.0
        yy, xx = np.ogrid[:h, :w]
        e = (((yy - (y0 + y1) / 2) / ((y1 - y0) / 2 + 1e-6)) ** 2 + ((xx - (x0 + x1) / 2) / ((x1 - x0) / 2 + 1e-6)) ** 2)
        return np.clip(1.2 - e, 0, 1).astype(np.float32)


class FakeUNets:
    def __init__(self, *a, **k):
        pass

    def predict_slice(self, fold, seed, img01):
        lab = np.digitize(img01, [0.2, 0.5, 0.8]).astype(np.uint8)   # 0.1->0, 0.3->1?  remap below
        return np.choose(lab, [0, 2, 1, 3]).astype(np.uint8)


common.load_notebook_namespace = lambda *a, **k: ns
backends_mod.build_backends = lambda names, *a, **k: [DiscModel(n) for n in names]
sources_mod.UNetBank = FakeUNets

sys.argv = ["run_acdc_prompting.py", "--root", str(tmp), "--cv-dir", str(tmp / "cv"),
            "--backends", "medsam,medsam2", "--sources", "oracle,unet", "--epi-margins", "0,10,20,40"]
runpy.run_path(str(REV / "run_acdc_prompting.py"), run_name="__main__")
# ---- synthetic M&Ms: 4D images, M&Ms label convention (1 LV, 2 MYO, 3 RV), info CSV
import nibabel as nib  # noqa: E402
import pandas as pd  # noqa: E402
mm = tmp / "MnM" / "Training" / "Labeled"
rows = []
for j, (code, vendor) in enumerate([("A0S9V9", "A"), ("B1C2D3", "B"), ("C4E5F6", "C")]):
    d = mm / code
    d.mkdir(parents=True)
    T = 6
    img4 = np.zeros((H, W, 4, T), np.float32)
    gt4 = np.zeros((H, W, 4, T), np.uint8)
    for t, scale in ((0, 1.0), (3, 0.8)):
        for z in range(4):
            im, lab = make_slice(scale * (1 - 0.08 * z))
            img4[..., z, t] = im * 400
            gt4[..., z, t] = np.choose(lab, [0, 3, 2, 1])   # ACDC -> M&Ms convention
    nib.save(nib.Nifti1Image(img4, np.diag([1.3, 1.3, 9.0, 1.0])), str(d / f"{code}_sa.nii.gz"))
    nib.save(nib.Nifti1Image(gt4, np.diag([1.3, 1.3, 9.0, 1.0])), str(d / f"{code}_sa_gt.nii.gz"))
    rows.append({"External code": code, "VendorName": f"V{vendor}", "Vendor": vendor, "Centre": j + 1,
                 "ED": 0, "ES": 3, "Pathology": "NOR"})
pd.DataFrame(rows).to_csv(tmp / "MnM" / "info.csv", index=False)
sys.argv = ["mnms_prepare.py", "--root", str(tmp), "--mnms-dir", str(tmp / "MnM"),
            "--info-csv", str(tmp / "MnM" / "info.csv")]
runpy.run_path(str(REV / "mnms_prepare.py"), run_name="__main__")
sys.argv = ["run_mnms_external.py", "--root", str(tmp), "--cv-dir", str(tmp / "cv"),
            "--backends", "medsam,medsam2", "--sources", "oracle,unet"]
runpy.run_path(str(REV / "run_mnms_external.py"), run_name="__main__")

sys.argv = ["stats_v3.py", "--root", str(tmp)]
runpy.run_path(str(REV / "stats_v3.py"), run_name="__main__")

import pandas as pd  # noqa: E402
s = pd.read_csv(tmp / "outputs/revision_media/acdc/acdc_summary.csv")
d = s[(s.metric == "dice") & (s.structure == "MYO") & (s.backend == "medsam") & (s.source == "oracle")]
print(d[d.strategy.isin(["paper_argmax", "hierarchy", "gapd_raw_selected", "gapd_selected"])][["strategy", "mean"]])
sel = json.loads((tmp / "outputs/revision_media/acdc/margin_selection.json").read_text())
print("selection:", sel["backends"]["medsam"])
assert d[d.strategy == "gapd_selected"]["mean"].iloc[0] > d[d.strategy == "paper_argmax"]["mean"].iloc[0]
print("SMOKE TEST PASSED", tmp)
shutil.rmtree(tmp, ignore_errors=True)
