"""Frozen promptable segmentation backends with one interface.

    ctx  = backend.prepare(img01, cache_key)        # once per slice (image encoder)
    prob = backend.prob(ctx, box_1024, (H, W))      # per box (prompt encoder + mask decoder)

Boxes are always given in the paper's 1024 x 1024 MedSAM coordinate frame (built by the
notebook's box_with_margin), so both models receive the geometrically identical prompt; MedSAM2
gets the same box rescaled to the native slice, because its own predictor resizes internally.

MedSAM  : the paper's frozen ViT-B checkpoint, through the notebook's own functions (and its
          on-disk embedding cache, so ACDC embeddings already computed are reused).
MedSAM2 : bowang-lab/MedSAM2 (SAM2.1 Hiera-T, 512 px), checkpoint MedSAM2_latest.pt, used frozen
          and slice by slice (image mode) with exactly the same box per slice as MedSAM, so the
          comparison isolates the model, not the prompting protocol. Its 3D propagation mode is a
          different prompting protocol (one key-slice box) and is deliberately not used here.
"""
from __future__ import annotations

import numpy as np


class MedSAMBackend:
    name = "medsam"

    def __init__(self, ns: dict, use_disk_cache: bool = True):
        self.ns = ns
        self.use_disk_cache = use_disk_cache
        ns["load_medsam"]()

    def prepare(self, img01, cache_key):
        if self.use_disk_cache and cache_key is not None:
            return self.ns["medsam_embed_slice_cached"](img01, cache_key)
        return self.ns["medsam_embed_slice"](img01)

    def prob(self, ctx, box_1024, out_hw):
        if box_1024 is None:
            return None
        return self.ns["medsam_prob_from_box"](ctx, box_1024, out_hw)


class MedSAM2Backend:
    name = "medsam2"

    def __init__(self, ckpt: str, config: str = "configs/sam2.1_hiera_t512.yaml", device=None):
        import torch
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as e:  # pragma: no cover - environment specific
            raise SystemExit(
                "MedSAM2 is not installed. In PowerShell:\n"
                "  git clone https://github.com/bowang-lab/MedSAM2\n"
                "  $env:SAM2_BUILD_CUDA=0; pip install -e .\\MedSAM2\n"
                "and download MedSAM2_latest.pt from https://huggingface.co/wanglab/MedSAM2") from e
        self.torch = torch
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = build_sam2(config, ckpt, device=dev, mode="eval")
        self.predictor = SAM2ImagePredictor(model)
        self.size = 1024.0  # the paper's box frame

    def prepare(self, img01, cache_key=None):
        rgb = np.repeat((np.clip(np.asarray(img01, dtype=np.float32), 0, 1) * 255.0).round().astype(np.uint8)[..., None], 3, axis=2)
        with self.torch.inference_mode():
            self.predictor.set_image(rgb)
        return img01.shape  # the predictor itself holds the features for this slice

    def prob(self, ctx, box_1024, out_hw):
        if box_1024 is None:
            return None
        H, W = out_hw
        b = np.asarray(box_1024, np.float32) * np.array([W, H, W, H], np.float32) / self.size
        with self.torch.inference_mode():
            logits, _, _ = self.predictor.predict(box=b, multimask_output=False, return_logits=True)
        return 1.0 / (1.0 + np.exp(-logits[0].astype(np.float32)))


def build_backends(names, ns, medsam2_ckpt=None, medsam2_config="configs/sam2.1_hiera_t512.yaml",
                   medsam_disk_cache=True):
    out = []
    for n in names:
        if n == "medsam":
            out.append(MedSAMBackend(ns, use_disk_cache=medsam_disk_cache))
        elif n == "medsam2":
            if not medsam2_ckpt:
                raise SystemExit("--medsam2-ckpt is required for the medsam2 backend")
            out.append(MedSAM2Backend(medsam2_ckpt, medsam2_config))
        else:
            raise SystemExit(f"unknown backend {n}")
    return out
