"""Smoke test for scripts/manuscript_figures.py (Section 15), runnable without data or a GPU.

It builds a small synthetic ACDC-like cohort (100 patients, ED/ES NIfTI volumes with ring-shaped
myocardium) and synthetic run tables with the exact column schemas written by Sections 10-11.
The box, metric, seeding and slice-position functions are taken from the notebook itself (parsed
from cardiac_mri_segmentation.ipynb), so the test exercises the real box constructions; only the
trained U-Net and MedSAM are replaced by deterministic stand-ins.

Run:  python -m pytest tests/test_section15_smoke.py -q
"""
import ast
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GROUPS = ["DCM", "HCM", "MINF", "NOR", "RV"]
STRUCTURES = ["RV", "MYO", "LV"]
NOTEBOOK_FUNCS = {"parse_info_cfg", "frame_paths", "list_patients", "normalize_slice", "tight_extent_1024",
                  "clip_box", "box_with_margin", "box_perturbed", "binary_dice", "sha256_seed",
                  "slice_positions", "position_bin", "holm_reject"}


def notebook_definitions(ns: dict) -> None:
    """Exec the selected function definitions from the notebook into ns."""
    nb = json.loads((REPO / "cardiac_mri_segmentation.ipynb").read_text())
    found = set()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in NOTEBOOK_FUNCS:
                exec(compile(ast.Module([node], []), "<notebook>", "exec"), ns)
                found.add(node.name)
    assert found == NOTEBOOK_FUNCS, f"missing from notebook: {NOTEBOOK_FUNCS - found}"


def synthetic_volume(rng, size=128, nz=8, shrink=0.0):
    yy, xx = np.mgrid[:size, :size]
    img = rng.normal(0.2, 0.05, (size, size, nz)).astype(np.float32)
    lab = np.zeros((size, size, nz), np.uint8)
    for z in range(nz):
        r = 22 * (1 - 0.08 * z) * (1 - shrink)
        d = np.hypot(yy - 64, xx - 64)
        lab[..., z][(np.hypot(yy - 64, xx - 30) < r * 0.8) & (d >= r + 6)] = 1   # RV
        lab[..., z][(d >= r) & (d < r + 6)] = 2                                # MYO ring
        lab[..., z][d < r] = 3                                                  # LV cavity
        img[..., z] += 0.6 * (lab[..., z] == 3) + 0.4 * (lab[..., z] == 1) + 0.1 * (lab[..., z] == 2)
    return img, lab


def build_cohort(root: Path):
    db = root / "data" / "ACDC" / "database"
    rng = np.random.default_rng(0)
    cache = {}
    for i in range(1, 101):
        p = db / "training" / f"patient{i:03d}"
        p.mkdir(parents=True)
        group = GROUPS[(i - 1) // 20]
        (p / "Info.cfg").write_text(f"ED: 1\nES: 9\nGroup: {group}\nHeight: 170\nNbFrame: 30\nWeight: 70\n")
        by_role = {}
        for role, frame, shrink in (("ED", 1, 0.0), ("ES", 9, 0.3)):
            img, lab = synthetic_volume(rng, shrink=shrink)
            aff = np.diag([1.4, 1.4, 10.0, 1.0])
            nib.save(nib.Nifti1Image(img, aff), str(p / f"patient{i:03d}_frame{frame:02d}.nii"))
            nib.save(nib.Nifti1Image(lab, aff), str(p / f"patient{i:03d}_frame{frame:02d}_gt.nii"))
            by_role[role] = [(np.clip(img[..., z], 0, 1), lab[..., z]) for z in range(img.shape[2])]
        cache[p.name] = by_role
    return db, cache


def write_tables(tables: Path):
    rng = np.random.default_rng(1)
    methods = ["U-Net", "UNet->MedSAM cascade", "oracle10", "perturbed", "margin0", "margin5", "margin20"]
    base = {"U-Net": 0.88, "UNet->MedSAM cascade": 0.7, "oracle10": 0.72, "perturbed": 0.78,
            "margin0": 0.6, "margin5": 0.68, "margin20": 0.8}
    rows = []
    for m in methods:
        for s in STRUCTURES:
            d = base[m] - (0.3 if s == "MYO" and m != "U-Net" else 0)
            rows.append({"method": m, "structure": s, "n": 100, "dice_mean": d, "dice_ci_lo": d - 0.02,
                         "dice_ci_hi": d + 0.02})
    pd.DataFrame(rows).to_csv(tables / "summary.csv", index=False)
    conf = []
    for fam, stat in (("RQ1", 0.9), ("RQ2", -0.1), ("RQ3", 0.05)):
        for s, p in zip(STRUCTURES, (0.36, 1e-4, 2e-3)):
            v = "supported" if (fam == "RQ1" and p < 0.05) else ("inconclusive" if fam == "RQ1" else
                                                                 ("no clear difference" if p > 0.05 else "U-Net better"))
            conf.append({"family": fam, "structure": s, "statistic": stat, "ci_lo": stat - 0.03,
                         "ci_hi": stat + 0.03, "p_raw": p, "holm_reject": p < 0.05, "verdict": v})
    pd.DataFrame(conf).to_csv(tables / "confirmatory_tests.csv", index=False)
    pd.DataFrame([{"method": m, "group": g, "structure": s, "n": 20, "dice_mean": rng.uniform(0.3, 0.95),
                   "dice_ci_lo": 0, "dice_ci_hi": 1} for m in methods for g in GROUPS for s in STRUCTURES]
                 ).to_csv(tables / "per_diagnosis.csv", index=False)
    pd.DataFrame([{"method": m, "role": r, "structure": s, "n": 100, "dice_mean": rng.uniform(0.3, 0.95),
                   "dice_ci_lo": 0, "dice_ci_hi": 1} for m in methods for r in ("ED", "ES") for s in STRUCTURES]
                 ).to_csv(tables / "ed_es_summary.csv", index=False)


def test_section15_runs_end_to_end(tmp_path):
    root = tmp_path
    db, cache = build_cohort(root)
    final = root / "outputs" / "cv_v2_final"
    (final / "tables").mkdir(parents=True)
    (final / "cv").mkdir(parents=True)
    write_tables(final / "tables")
    (root / "splits").mkdir()
    shutil.copy(REPO / "splits" / "acdc_5fold_seed4200.json", root / "splits" / "acdc_5fold_seed4200.json")
    shutil.copy(REPO / "splits" / "acdc_5fold_seed4200.json", final / "cv" / "folds.json")
    folds = json.loads((final / "cv" / "folds.json").read_text())["folds"]

    ns = {"np": np, "pd": pd, "plt": plt, "nib": nib, "hashlib": hashlib, "json": json, "Path": Path,
          "random": __import__("random"),
          "ROOT": root, "ACDC_DB": db, "LABELS": {"background": 0, "RV": 1, "MYO": 2, "LV": 3},
          "STRUCTURES": STRUCTURES, "MEDSAM_IMG_SIZE": 1024, "ORACLE_MARGIN_1024": 10, "N_FOLDS": 5,
          "TRAIN_SEEDS": [42, 123, 2026], "UNET_EPOCHS": 60, "RQ1_DICE_TARGET": 0.85, "HOLM_ALPHA": 0.05,
          "OVERLAY_CMAP": ListedColormap([(0, 0, 0, 0), (0.12, 0.47, 0.9, 0.55), (0.18, 0.75, 0.35, 0.55),
                                          (0.98, 0.85, 0.1, 0.55)]),
          "_PATIENT_FOLD": {n: fi for fi, names in enumerate(folds) for n in names},
          "rel": lambda p: str(p)}
    notebook_definitions(ns)
    ns["cv_patients_all"] = ns["list_patients"](db / "training")

    # Stand-ins for the trained models: deterministic, label-derived predictions.
    def eroded(lab):
        out = lab.copy()
        out[(lab == 2) & (np.roll(lab, 2, axis=0) != 2)] = 0
        return out

    ns["load_patient_slices"] = lambda patient: cache[patient]
    ns["load_fold_seed_unet"] = lambda fold, seed: None
    def unet_stand_in(model, img01):
        from scipy import ndimage
        lv = ndimage.binary_opening(img01 > 0.7, iterations=2)
        ring = ndimage.binary_dilation(lv, iterations=7) & ~lv
        return np.where(lv, 3, np.where(ring, 2, 0)).astype(np.uint8)

    ns["unet_slice_pred"] = unet_stand_in
    ns["all_method_slice_preds"] = lambda patient, role, z, img01, lab, seed, all_draws=False, include_gt=True: {
        "U-Net": lab.copy(), "Cascade": eroded(eroded(lab)), "Oracle box": eroded(lab), "Perturbed box": [lab.copy()]}

    plt.show = lambda *a, **k: None
    exec(compile((REPO / "scripts" / "manuscript_figures.py").read_text(), "manuscript_figures.py", "exec"), ns)

    figs = final / "figures_manuscript"
    for name in ("fig1_pipeline_block_diagram.png", "fig3_8_box_construction.png",
                 "fig_dice_heatmaps.png", "fig_forest_confirmatory.png"):
        assert (figs / name).stat().st_size > 10_000, name
    cohort = pd.read_csv(final / "tables" / "cohort_summary.csv").set_index("property")["value"]
    assert cohort["ED/ES image and mask files hashed"] == "400"
    assert cohort["Diagnostic groups"] == "DCM 20, HCM 20, MINF 20, NOR 20, RV 20"
    adj = pd.read_csv(final / "tables" / "confirmatory_tests_holm_adjusted.csv")
    rq1 = adj[adj["family"] == "RQ1"].set_index("structure")["p_holm"]
    assert abs(rq1["RV"] - 0.36) < 1e-9 and abs(rq1["MYO"] - 3e-4) < 1e-9
    # Holm-adjusted p < alpha must agree with the notebook's own holm_reject decisions
    for fam, sub in adj.groupby("family"):
        assert list(sub["p_holm"] < 0.05) == ns["holm_reject"](list(sub["p_raw"]))
