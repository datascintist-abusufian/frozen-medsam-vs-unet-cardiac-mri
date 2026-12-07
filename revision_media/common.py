"""Shared machinery for the Medical Image Analysis revision experiments.

Every runner in this folder executes the code cells of Sections 1-8 of
cardiac_mri_segmentation.ipynb in one Python namespace (definitions, data audit, folds, cache),
exactly as scripts/run_cascade_merge_local.py does, so the new experiments use the paper's own
preprocessing, box construction, metrics and fold assignment rather than re-implementations.
Nothing here retrains or changes the locked confirmatory pipeline.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REVISION_DIR = Path(__file__).resolve().parent
PROTOCOL_V3 = REVISION_DIR / "PROTOCOL_v3.md"


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, x):
        for st in self.streams:
            st.write(x)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()

    def __getattr__(self, name):
        return getattr(self.streams[0], name)


def start_log(root: Path, tag: str) -> Path:
    """Mirror stdout/stderr to outputs/<tag>_<date>.log (PowerShell consoles default to cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    log_dir = root / "outputs" / "revision_media" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{tag}_{_dt.datetime.now():%Y%m%d_%H%M}.log"
    fh = open(path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, fh)
    sys.stderr = _Tee(sys.stderr, fh)
    print(f"log file: {path}")
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def protocol_record() -> dict:
    """Recorded with every output so each table can be traced to the protocol text it ran under."""
    return {"protocol_v3_sha256": sha256_file(PROTOCOL_V3) if PROTOCOL_V3.exists() else None,
            "run_started": _dt.datetime.now().isoformat(timespec="seconds")}


def gpu_check():
    import torch
    print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}, "
          f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} (compute capability {cap[0]}.{cap[1]})")
        if cap[0] >= 12 and "sm_120" not in " ".join(torch.cuda.get_arch_list()):
            sys.exit("This PyTorch build does not support RTX 50-series GPUs (sm_120). Install a CUDA "
                     "12.8 build: pip install --upgrade torch torchvision --index-url "
                     "https://download.pytorch.org/whl/cu128")
    else:
        print("WARNING: no CUDA GPU visible - this will run on CPU and be very slow.")


def _clean(src: str) -> str:
    out = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))]
    s = "\n".join(out)
    return re.sub(r"subprocess\.run\(\[sys\.executable, \"-m\", \"pip\", \"install\".*?check=True\)",
                  "pass  # pip install skipped (install requirements once yourself)", s, flags=re.S)


def find_cv_dir(root: Path, cv_dir: str | None) -> Path:
    if cv_dir:
        return Path(cv_dir).resolve()

    def has_ckpts(d: Path) -> bool:
        return (d / "folds.json").exists() and any(d.glob("fold_*/seed_*/unet.pt"))

    cands = [root / "outputs" / "cv_v2_final" / "cv", root / "outputs" / "cv"]
    cands += sorted(p.parent for p in (root / "outputs").glob("**/folds.json"))
    hit = next((c for c in cands if has_ckpts(c)), None)
    return hit or next((c for c in cands if (c / "folds.json").exists()), root / "outputs" / "cv")


def load_notebook_namespace(root: Path, notebook: str | None, cv_dir: Path, sections=range(1, 9)) -> dict:
    """Run the requested notebook sections in one namespace and return it."""
    os.chdir(root)  # the notebook uses ROOT = Path.cwd()
    nb_path = Path(notebook) if notebook else root / "cardiac_mri_segmentation.ipynb"
    if not nb_path.exists():
        sys.exit(f"Notebook not found: {nb_path}. Pass --notebook.")
    cells = json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
    code_by_section: dict[int, list[str]] = {}
    current = None
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            m = re.match(r"\s*##\s*(\d+)\.", src)
            if m:
                current = int(m.group(1))
        elif c["cell_type"] == "code" and current is not None:
            code_by_section.setdefault(current, []).append(src)
    missing = [s for s in sections if s not in code_by_section]
    if missing:
        sys.exit(f"Could not find notebook sections {missing}.")

    import matplotlib
    matplotlib.use("Agg")
    ns = {"__name__": "__main__"}
    for sec in sections:
        print(f"--- notebook Section {sec} ---")
        for src in code_by_section[sec]:
            exec(compile(_clean(src), f"<notebook section {sec}>", "exec"), ns)
            if sec == 1:
                ns["PATHS"]["cv"] = cv_dir
                cv_dir.mkdir(parents=True, exist_ok=True)
                raw = ns["PATHS"]["raw"]
                has_raw = any((c.parent / "testing").exists() for c in raw.rglob("training"))
                if not has_raw and (root / "database" / "training").exists():
                    ns["PATHS"]["raw"] = root / "database"
                    print(f"using ACDC data in {root / 'database'}")
    return ns


def out_dir(root: Path, *parts) -> Path:
    d = root / "outputs" / "revision_media"
    for p in parts:
        d = d / p
    d.mkdir(parents=True, exist_ok=True)
    return d
