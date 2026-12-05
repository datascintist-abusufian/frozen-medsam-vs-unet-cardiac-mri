r"""Train the 15 fold x seed U-Nets locally, then run the Section 15 merge ablation for the
CASCADE (and the oracle) - Windows / PowerShell, single GPU, no Colab, no Jupyter.

Training is resumable: each finished U-Net is saved to outputs\cv\fold_XX\seed_Y\unet.pt with
a _complete.json marker, and is skipped on the next run. Stop with Ctrl+C and rerun at any time.

Original description of the shared machinery:
Run the Section 15 merge ablation locally (Windows / PowerShell, single GPU), no Colab, no Jupyter.

It executes the code cells of Sections 1-8 of YOUR cardiac_mri_segmentation.ipynb (definitions,
data acquisition/audit, folds, cache), trains any missing U-Nets, then runs
section15_merge_ablation.py in the same namespace.

Usage (PowerShell, from the project folder that holds the notebook):
    python run_cascade_merge_local.py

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
matplotlib.use("Agg")

import datetime as _dt
class _Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, x):
        for st in self.streams: st.write(x); st.flush()
    def flush(self):
        for st in self.streams: st.flush()
    def __getattr__(self, name):          # isatty, encoding, fileno ... from the console stream
        return getattr(self.streams[0], name)
_LOG_DIR = Path(args.root).resolve() / "outputs"
_LOG_DIR.mkdir(parents=True, exist_ok=True)
_LOG_PATH = _LOG_DIR / f"cascade_merge_run_{_dt.datetime.now():%Y%m%d_%H%M}.log"
_logf = open(_LOG_PATH, "w", encoding="utf-8")
sys.stdout = _Tee(sys.stdout, _logf)
sys.stderr = _Tee(sys.stderr, _logf)
print(f"log file: {_LOG_PATH}")  # save figures to disk, never open windows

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
oracle_only = False   # this runner always includes the cascade (U-Nets are trained below)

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

# ---- Train the 15 U-Nets (Section 7 code, protocol settings) --------------------------------------
import time as _time
_folds = list(range(ns["N_FOLDS"]))
_seeds = list(ns["TRAIN_SEEDS"])
print(f"\n--- training U-Nets: {len(_folds)} folds x {len(_seeds)} seeds, "
      f"{ns['UNET_EPOCHS']} epochs each (finished ones are skipped) ---")
_t_all = _time.time(); _done = 0
for _f in _folds:
    for _sd in _seeds:
        _t0 = _time.time()
        _ckpt, _info = ns["train_unet_fold_seed"](_f, _sd)
        if _ckpt is None:
            sys.exit(f"U-Net fold {_f} seed {_sd} FAILED (non-finite training). See {cv_dir}.")
        _done += 1
        _el = (_time.time() - _t0) / 60
        _avg = (_time.time() - _t_all) / 60 / _done
        print(f"  fold {_f} seed {_sd}: done in {_el:.1f} min "
              f"(final train loss {_info['final_train_loss']:.4f}); "
              f"{_done}/{len(_folds) * len(_seeds)} done, about {_avg * (len(_folds) * len(_seeds) - _done):.0f} min left")
print(f"all U-Nets ready ({(_time.time() - _t_all) / 60:.1f} min)")

# ---- Section 15: oracle + cascade -----------------------------------------------------------------
ns["SECTION15_CV_DIR"] = cv_dir
ns["SECTION15_SEEDS"] = _seeds
ns["SECTION15_TAG"] = "_with_cascade"
print("\n--- running Section 15 merge ablation (oracle + cascade, 3 seeds) ---")
exec(compile(sec15_path.read_text(encoding="utf-8"), str(sec15_path), "exec"), ns)
print("\nDone. Tables:", cv_dir.parent / "tables", " Figure:", cv_dir.parent / "figures_journal")
print("Full log:", _LOG_PATH)
