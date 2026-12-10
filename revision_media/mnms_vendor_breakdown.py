r"""Per-vendor paired differences on M&Ms (exploratory; Table "M&Ms by vendor").
MedSAM with U-Net-cascade boxes: GAPD minus conventional, and GAPD cascade minus U-Net, paired by
subject, 95% bootstrap CI (2,000 resamples, numpy default_rng(0)), plus counts of positive differences.
Writes outputs/revision_media/stats/mnms_vendor_paired.csv.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
a = ap.parse_args()
base = Path(a.root) / "outputs" / "revision_media"
d = pd.read_csv(base / "mnms" / "mnms_subject_avg.csv")
rng = np.random.default_rng(0)

def get(be, src, st, s):
    return d[(d.backend == be) & (d.source == src) & (d.strategy == st) & (d.structure == s)].set_index("subject")

def boot(x, n=2000):
    b = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

rows = []
for s in ("RV", "MYO", "LV"):
    for v in ("A", "B", "C", "D", "all"):
        g_ = get("medsam", "unet", "gapd_fixed", s)
        c_ = get("medsam", "unet", "paper_argmax", s)
        u_ = get("segmenter", "unet", "segmenter", s)
        if v != "all":
            g_ = g_[g_.vendor == v]
        k = g_.index
        gain = (g_.dice - c_.dice.loc[k]).values
        vs_u = (g_.dice - u_.dice.loc[k]).values
        m1, m2 = boot(gain), boot(vs_u)
        rows.append({"structure": s, "vendor": v, "n": len(k),
                     "gapd_minus_conv": m1[0], "ci_lo": m1[1], "ci_hi": m1[2], "n_gapd_better": int((gain > 0).sum()),
                     "gapd_minus_unet": m2[0], "ci_lo_u": m2[1], "ci_hi_u": m2[2], "n_gapd_beats_unet": int((vs_u > 0).sum())})
out = pd.DataFrame(rows)
(base / "stats").mkdir(parents=True, exist_ok=True)
out.to_csv(base / "stats" / "mnms_vendor_paired.csv", index=False)
print(out.round(3).to_string(index=False))
print("wrote", base / "stats" / "mnms_vendor_paired.csv")
