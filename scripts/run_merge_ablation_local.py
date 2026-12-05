"""Run the Section 15 merge ablation locally (Windows / PowerShell, single GPU), no Colab, no Jupyter.

It executes the code cells of Sections 1-8 of YOUR cardiac_mri_segmentation.ipynb (definitions,
data acquisition/audit, folds, cache - nothing is retrained), then runs
section15_merge_ablation.py in the same namespace.

Usage (PowerShell, from the project folder that holds the notebook):
    python run_merge_ablation_local.py
    python run_merge_ablation_local.py --root D:\\path\\to\\project --oracle-only

Put section15_merge_ablation.py next to this file.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".", help="project folder (holds data/, checkpoints/, outputs/)")
ap.add_argument("--notebook", default=None, help="path to cardiac_mri_segmentation.ipynb")
ap.add_argument("--cv-dir", default=None,
                help="folder holding folds.json and fold_XX/seed_Y/unet.pt (auto-detected if omitted)")
ap.add_argument("--oracle-only", action="store_true",
                help="skip the cascade (no U-Net checkpoints needed)")
args = ap.parse_args()

# PowerShell consoles often default to cp1252; the notebook prints Unicode.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import matplotlib
matplotlib.use("Agg")  # save figures to disk, never open windows

root = Path(args.root).resolve()
os.chdir(root)  # the notebook uses ROOT = Path.cwd()
nb_path = Path(args.notebook) if args.notebook else root / "cardiac_mri_segmentation.ipynb"
if not nb_path.exists():
    sys.exit(f"Notebook not found: {nb_path}. Pass --notebook.")
sec15_path = HERE / "section15_merge_ablation.py"
if not sec15_path.exists():
    sys.exit(f"Put section15_merge_ablation.py next to this script ({HERE}).")

# ---- GPU check --------------------------------------------------------------------------------
import torch
print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}, cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {name}  (compute capability {cap[0]}.{cap[1]})")
    if cap[0] >= 12 and "sm_120" not in " ".join(torch.cuda.get_arch_list()):
        sys.exit("This PyTorch build does not support RTX 50-series GPUs (sm_120). Install a CUDA 12.8 "
                 "build:  pip install --upgrade torch torchvision --index-url "
                 "https://download.pytorch.org/whl/cu128")
else:
    print("WARNING: no CUDA GPU visible - this will run on CPU and be very slow.")

# ---- Find the run folder with the 15 trained U-Nets -------------------------------------------
def has_ckpts(d: Path) -> bool:
    return (d / "folds.json").exists() and any(d.glob("fold_*/seed_*/unet.pt"))

if args.cv_dir:
    cv_dir = Path(args.cv_dir).resolve()
else:
    cands = [root / "outputs" / "cv_v2_final" / "cv", root / "outputs" / "cv"]
    cands += sorted(p.parent for p in (root / "outputs").glob("**/folds.json"))
    cv_dir = next((c for c in cands if has_ckpts(c)), None)
    if cv_dir is None:
        cv_dir = next((c for c in cands if (c / "folds.json").exists()), root / "outputs" / "cv")

n_ckpt = len(list(cv_dir.glob("fold_*/seed_*/unet.pt"))) if cv_dir.exists() else 0
print(f"run folder: {cv_dir}  ({n_ckpt} U-Net checkpoints found; 15 expected)")
oracle_only = args.oracle_only
if not oracle_only and n_ckpt < 15:
    print("Fewer than 15 checkpoints found -> running the ORACLE-box condition only.\n"
          "To include the cascade, copy outputs/cv_v2_final/cv (folds.json + fold_XX/seed_Y/unet.pt)\n"
          "from your full run into this project, or pass --cv-dir.")
    oracle_only = True

# ---- Load Sections 1-8 from the notebook --------------------------------------------------------
nb = json.loads(nb_path.read_text(encoding="utf-8"))
cells = nb["cells"]
code_by_section = {}
current = None
for c in cells:
    src = "".join(c["source"])
    if c["cell_type"] == "markdown":
        m = re.match(r"\s*##\s*(\d+)\.", src)
        if m:
            current = int(m.group(1))
    elif c["cell_type"] == "code" and current is not None:
        code_by_section.setdefault(current, []).append(src)

missing = [s for s in range(1, 9) if s not in code_by_section]
if missing:
    sys.exit(f"Could not find notebook sections {missing}.")

def clean(src: str) -> str:
    # drop IPython-only lines (!pip, %magic) and the Colab pip-install / upload block
    out = []
    for line in src.splitlines():
        if line.lstrip().startswith(("!", "%")):
            continue
        out.append(line)
    s = "\n".join(out)
    s = re.sub(r"subprocess\.run\(\[sys\.executable, \"-m\", \"pip\", \"install\".*?check=True\)",
               "pass  # pip install skipped (install requirements.txt once yourself)", s, flags=re.S)
    return s

ns = {"__name__": "__main__"}
for sec in range(1, 9):
    print(f"\n--- running notebook Section {sec} ---")
    for src in code_by_section[sec]:
        code = clean(src)
        if sec == 1:
            exec(compile(code, f"<notebook section {sec}>", "exec"), ns)
            # point the run folder (folds, embedding cache) at the completed full run
            ns["PATHS"]["cv"] = cv_dir
            cv_dir.mkdir(parents=True, exist_ok=True)
            # ACDC unzipped as <project>\database\{training,testing}: use it where it is
            raw = ns["PATHS"]["raw"]
            has_raw = any((c.parent / "testing").exists() for c in raw.rglob("training"))
            if not has_raw and (root / "database" / "training").exists():
                ns["PATHS"]["raw"] = root / "database"
                print(f"using ACDC data in {root / 'database'}")
        else:
            exec(compile(code, f"<notebook section {sec}>", "exec"), ns)

# ---- Section 15 ----------------------------------------------------------------------------------
ns["SECTION15_CV_DIR"] = cv_dir
ns["SECTION15_SEEDS"] = [] if oracle_only else ns["TRAIN_SEEDS"]
print(f"\n--- running Section 15 merge ablation ({'oracle only' if oracle_only else 'oracle + cascade, 3 seeds'}) ---")
exec(compile(sec15_path.read_text(encoding="utf-8"), str(sec15_path), "exec"), ns)

# Reproduction check against the paper (oracle box, merged label map = the paper's pipeline)
_pp = ns["per_patient"]
_or = _pp[_pp["method"] == "Oracle box"]
_paper = {"MYO": 0.486, "RV": 0.936}
print("\n=== Reproduction check (oracle box, after merge) ===")
for s, v in _paper.items():
    got = float(_or[f"{s}_dice_post"].mean())
    flag = "OK" if abs(got - v) <= 0.01 else "DIFFERS - tell Claude before using these numbers"
    print(f"{s}: this run {got:.3f}  vs paper {v:.3f}  -> {flag}")
print("\nDone. Outputs are in:", cv_dir.parent)
