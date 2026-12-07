r"""Confirmatory tests of PROTOCOL_v3.md, plus the exploratory comparison tables.

Six families of three tests (RV, MYO, LV); C2, C4 and C6 (MedSAM2) are exploratory because
MedSAM2 was trained on ACDC and M&Ms (PROTOCOL_v3.md, section 5), leaving nine confirmatory tests.
Each test is a paired per-patient (ACDC) or per-subject
(M&Ms) Dice difference, two-sided null-centred bootstrap p (10,000 resamples, plus-one),
Holm-Bonferroni within the family -- the paper's procedure, unchanged.

  C1 ACDC  MedSAM  U-Net-cascade: gapd_selected  - paper_argmax
  C2 ACDC  MedSAM2 U-Net-cascade: gapd_selected  - paper_argmax
  C3 M&Ms  MedSAM  U-Net-cascade: gapd_fixed     - paper_argmax
  C4 M&Ms  MedSAM2 U-Net-cascade: gapd_fixed     - paper_argmax
  C5 M&Ms  MedSAM  U-Net-cascade gapd_fixed      - U-Net
  C6 M&Ms  MedSAM2 U-Net-cascade gapd_fixed      - U-Net

Everything else (nnU-Net, oracle prompts, nnU-Net-prompted cascades, margins, clean-up ablation,
vendor breakdowns) is exploratory: estimates and 95% CIs only, never a verdict.

    python revision_media\stats_v3.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

from common import out_dir, protocol_record  # noqa: E402
from stats_core import bootstrap_ci, holm_adjusted, holm_reject, null_centred_bootstrap_p  # noqa: E402

STRUCT = ["RV", "MYO", "LV"]


def cell(df, key, backend, source, strategy, s):
    x = df[(df.backend == backend) & (df.source == source) & (df.strategy == strategy) & (df.structure == s)]
    return x.set_index(key)["dice"]


EXPLORATORY = ("C2", "C4", "C6")   # MedSAM2 saw ACDC and M&Ms in pre-training (PROTOCOL_v3 sec. 5)


def family(df, key, name, a, b):
    status = "exploratory" if name.startswith(EXPLORATORY) else "confirmatory"
    rows = []
    for s in STRUCT:
        xa, xb = cell(df, key, *a, s), cell(df, key, *b, s)
        common = xa.index.intersection(xb.index)
        d = (xa.loc[common] - xb.loc[common]).dropna().values
        if len(d) == 0:
            rows.append({"family": name, "status": status, "structure": s, "n": 0})
            continue
        est, lo, hi = bootstrap_ci(d)
        _, p = null_centred_bootstrap_p(d, 0.0, "two-sided")
        rows.append({"family": name, "status": status, "structure": s, "n": len(d), "A": "|".join(a), "B": "|".join(b),
                     "mean_A": float(xa.loc[common].mean()), "mean_B": float(xb.loc[common].mean()),
                     "diff": est, "ci_lo": lo, "ci_hi": hi, "p_raw": p})
    ok = [r for r in rows if r.get("n")]
    if ok:
        ps = [r["p_raw"] for r in ok]
        for r, rej, adj in zip(ok, holm_reject(ps), holm_adjusted(ps)):
            r["p_holm"] = float(adj)
            if status == "exploratory":
                r["verdict"] = "exploratory (no verdict)"
            else:
                r["verdict"] = ("A > B" if r["diff"] > 0 else "A < B") if rej else "no significant difference"
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    acdc_p = out_dir(root, "acdc") / "acdc_patient_seedavg.csv"
    mnms_p = out_dir(root, "mnms") / "mnms_subject_avg.csv"
    rows = []
    if acdc_p.exists():
        A = pd.read_csv(acdc_p)
        rows += family(A, "patient", "C1 ACDC MedSAM", ("medsam", "unet", "gapd_selected"), ("medsam", "unet", "paper_argmax"))
        rows += family(A, "patient", "C2 ACDC MedSAM2", ("medsam2", "unet", "gapd_selected"), ("medsam2", "unet", "paper_argmax"))
    else:
        print(f"(no {acdc_p}; ACDC families skipped)")
    if mnms_p.exists():
        M = pd.read_csv(mnms_p)
        rows += family(M, "subject", "C3 M&Ms MedSAM", ("medsam", "unet", "gapd_fixed"), ("medsam", "unet", "paper_argmax"))
        rows += family(M, "subject", "C4 M&Ms MedSAM2", ("medsam2", "unet", "gapd_fixed"), ("medsam2", "unet", "paper_argmax"))
        rows += family(M, "subject", "C5 M&Ms MedSAM vs U-Net", ("medsam", "unet", "gapd_fixed"), ("segmenter", "unet", "segmenter"))
        rows += family(M, "subject", "C6 M&Ms MedSAM2 vs U-Net", ("medsam2", "unet", "gapd_fixed"), ("segmenter", "unet", "segmenter"))
    else:
        print(f"(no {mnms_p}; M&Ms families skipped)")
    out = out_dir(root, "stats")
    res = pd.DataFrame(rows)
    res.to_csv(out / "confirmatory_v3.csv", index=False)
    (out / "confirmatory_v3_record.json").write_text(json.dumps(protocol_record(), indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.drop(columns=[c for c in ("A", "B") if c in res], errors="ignore").round(4).to_string(index=False))

    # exploratory: the main comparison table of the revised paper (all methods, Dice mean [CI])
    for name, path, key in (("acdc", acdc_p, "patient"), ("mnms", mnms_p, "subject")):
        if not path.exists():
            continue
        D = pd.read_csv(path)
        keep = D.strategy.isin(["segmenter", "paper_argmax", "hierarchy", "gapd_selected",
                                "gapd_raw_selected", "gapd_fixed", "gapd_raw_fixed"])
        tab = []
        for (be, src, st, s), g in D[keep].groupby(["backend", "source", "strategy", "structure"]):
            m, lo, hi = bootstrap_ci(g.dice.values)
            mh, loh, hih = bootstrap_ci(g.hd95.values)
            tab.append({"backend": be, "source": src, "strategy": st, "structure": s, "n": len(g),
                        "dice": f"{m:.3f} [{lo:.3f}, {hi:.3f}]", "hd95_mm": f"{mh:.2f} [{loh:.2f}, {hih:.2f}]"})
        pd.DataFrame(tab).to_csv(out / f"main_table_{name}.csv", index=False)
        print(f"wrote {out / f'main_table_{name}.csv'}")


if __name__ == "__main__":
    main()
