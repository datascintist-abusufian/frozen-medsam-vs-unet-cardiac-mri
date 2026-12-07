"""Where box prompts come from: ground truth (oracle), the paper's U-Nets, or nnU-Net."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class UNetBank:
    """The 15 fold x seed U-Nets of the main protocol, loaded lazily from the run folder."""

    def __init__(self, ns: dict, cv_dir: Path):
        self.ns, self.cv_dir, self.models = ns, Path(cv_dir), {}

    def model(self, fold: int, seed: int):
        key = (fold, seed)
        if key not in self.models:
            import torch
            ckpt = self.cv_dir / f"fold_{fold:02d}" / f"seed_{seed}" / "unet.pt"
            if not ckpt.exists():
                raise SystemExit(f"missing U-Net checkpoint {ckpt}")
            m = self.ns["build_unet"]()
            state = torch.load(str(ckpt), map_location=self.ns["DEVICE"])
            m.load_state_dict(state["state_dict"])
            m.eval()
            self.models[key] = m
        return self.models[key]

    def predict_slice(self, fold: int, seed: int, img01: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        ns = self.ns
        with torch.no_grad():
            logits = self.model(fold, seed)(ns["resize_image"](img01, ns["UNET_IMG_SIZE"])[None].to(ns["DEVICE"]))
            up = F.interpolate(logits, size=img01.shape, mode="bilinear", align_corners=False)
        return torch.argmax(up, dim=1)[0].cpu().numpy().astype(np.uint8)


class NNUNetPredictions:
    """nnU-Net label volumes written as <case_id>.nii.gz, case_id = <patient>_<ED|ES>.

    ACDC: pass the trainer folder (…/nnUNetTrainer_250epochs__nnUNetPlans__2d); each patient is
    read from fold_<k>/validation/ of the fold in which it was held out, i.e. nnU-Net's own
    out-of-fold prediction with the final checkpoint, never a model that saw the patient.
    M&Ms: pass a folder of fold_<k>/ prediction folders written by nnUNetv2_predict -f k.
    """

    def __init__(self, root: Path, layout: str):
        self.root, self.layout = Path(root), layout
        self._cache = {}

    def volume(self, case_id: str, fold: int) -> np.ndarray:
        key = (case_id, fold)
        if key not in self._cache:
            import nibabel as nib
            sub = self.root / f"fold_{fold}" / ("validation" if self.layout == "acdc" else "")
            path = sub / f"{case_id}.nii.gz"
            if not path.exists():
                raise SystemExit(f"missing nnU-Net prediction {path}")
            if len(self._cache) >= 16:          # small LRU: one subject x 2 phases x 5 folds
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = np.asarray(nib.load(str(path)).dataobj).astype(np.uint8)
        return self._cache[key]
