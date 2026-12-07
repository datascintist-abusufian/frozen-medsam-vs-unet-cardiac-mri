"""The paper's inferential procedures, copied verbatim from notebook Section 10 so the revision
uses identical statistics (patient-level percentile bootstrap CI; null-centred bootstrap p with
plus-one correction; Holm-Bonferroni within a family)."""
from __future__ import annotations

import numpy as np

BOOTSTRAP_N_CI = 2000
BOOTSTRAP_N_P = 10000
BOOTSTRAP_SEED = 42
HOLM_ALPHA = 0.05


def bootstrap_ci(values, n=BOOTSTRAP_N_CI, seed=BOOTSTRAP_SEED):
    vals = np.asarray([v for v in values if not (isinstance(v, float) and np.isnan(v))], dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n, len(vals)), replace=True).mean(axis=1)
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def null_centred_bootstrap_p(values, theta0: float, alternative: str,
                             B: int = BOOTSTRAP_N_P, seed: int = BOOTSTRAP_SEED):
    vals = np.asarray([v for v in values if not np.isnan(v)], dtype=float)
    t_obs = float(vals.mean())
    n = len(vals)
    rng = np.random.default_rng(seed)
    boot_means = rng.choice(vals, size=(B, n), replace=True).mean(axis=1)
    centred = boot_means - t_obs + theta0
    if alternative == "greater":
        extreme = int(np.sum(centred >= t_obs))
    else:
        extreme = int(np.sum(np.abs(centred - theta0) >= np.abs(t_obs - theta0)))
    return t_obs, (extreme + 1) / (B + 1)


def holm_reject(pvals, alpha: float = HOLM_ALPHA):
    m = len(pvals)
    order = np.argsort(pvals)
    reject = [False] * m
    for rank, idx in enumerate(order):
        if pvals[idx] <= alpha / (m - rank):
            reject[idx] = True
        else:
            break
    return reject


def holm_adjusted(pvals):
    """Holm step-down adjusted p-values (for reporting next to the reject decisions)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj
