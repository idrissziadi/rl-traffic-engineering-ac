"""Evaluation metrics and statistical tools.

All per-day metrics are computed from per-step arrays produced identically for every
method (baselines and agents), on the same frozen scenarios.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats

from te_rl.traffic import SpikeEvent

REACTION_TOLERANCE = 0.10  # "recovered" = MLU within +10 % of the clairvoyant LP MLU
SPIKE_IMPACT_THRESHOLD = 0.10  # spike counted only if it raises the LP MLU by >= 10 %
OVERLOAD_THRESHOLD = 1.0
P95 = 95.0


def day_metrics(
    mlu: np.ndarray,
    overflow: np.ndarray,
    splits: np.ndarray,
    lp_mlu: np.ndarray,
    peak_mask: np.ndarray,
) -> dict[str, float]:
    """Summary metrics of one routed day.

    Args:
        mlu: ``(T,)`` max link utilisation per step.
        overflow: ``(T,)`` traffic above capacity / total demand, per step.
        splits: ``(T, P, K)`` split ratios applied at each step.
        lp_mlu: ``(T,)`` clairvoyant LP MLU of the same steps.
        peak_mask: ``(T,)`` True for peak-hour steps.
    """
    churn = np.abs(np.diff(splits, axis=0)).sum(-1).mean(-1)  # mean over pairs of L1
    mean_mlu = float(mlu.mean())
    lp_mean = float(lp_mlu.mean())
    return {
        "mean_mlu": mean_mlu,
        "p95_mlu": float(np.percentile(mlu, P95)),
        "peak_mlu": float(mlu[peak_mask].mean()),
        "max_mlu": float(mlu.max()),
        "frac_overload": float((mlu > OVERLOAD_THRESHOLD).mean()),
        "overflow": float(overflow.mean()),
        "churn": float(churn.mean()) if churn.size else 0.0,
        # concentration: mean share of each pair's most used path (1 = single-path routing)
        "max_share": float(splits.max(-1).mean()),
        "lp_mean": lp_mean,
        "gap_pct": 100.0 * (mean_mlu / lp_mean - 1.0),
    }


def spike_reactions(
    mlu: np.ndarray,
    lp_mlu: np.ndarray,
    events: Sequence[SpikeEvent],
    tolerance: float = REACTION_TOLERANCE,
    impact: float = SPIKE_IMPACT_THRESHOLD,
) -> list[dict[str, Any]]:
    """Reaction time of a method to each spike of a day.

    A spike is *impacting* if the LP MLU during the spike exceeds the LP MLU of the step
    before it by at least ``impact`` (a method-independent criterion, so every method is
    judged on the same events). The reaction time is the number of steps from the spike
    start to the first step where ``mlu <= (1 + tolerance) * lp_mlu``. If this never
    happens during the spike, the time is censored at the spike duration
    (``resolved = False``). With previous-step information, a causal controller cannot do
    better than 1 step on a spike that hurts from its first step.
    """
    out = []
    for i, ev in enumerate(events):
        before = lp_mlu[ev.start - 1] if ev.start > 0 else lp_mlu[ev.start]
        window = slice(ev.start, ev.end)
        impacting = bool(lp_mlu[window].max() >= (1.0 + impact) * before)
        ok = np.flatnonzero(mlu[window] <= (1.0 + tolerance) * lp_mlu[window])
        resolved = ok.size > 0
        out.append(
            {
                "event": i,
                "start": ev.start,
                "duration": ev.end - ev.start,
                "multiplier": ev.multiplier,
                "impacting": impacting,
                "resolved": bool(resolved),
                "reaction_steps": int(ok[0]) if resolved else ev.end - ev.start,
            }
        )
    return out


# ---------------------------------------------------------------------------- statistics
def wilcoxon_less(x: np.ndarray, y: np.ndarray) -> float:
    """One-sided paired Wilcoxon signed-rank p-value for H1: ``x < y``."""
    diff = np.asarray(x) - np.asarray(y)
    if np.allclose(diff, 0.0):
        return 1.0
    return float(stats.wilcoxon(diff, alternative="less", zero_method="wilcox").pvalue)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI.

    ``values`` is ``(n_days,)`` or ``(n_seeds, n_days)``. In the 2-D case the bootstrap is
    hierarchical: seeds are resampled, then days (paired across seeds, since all seeds are
    evaluated on the same days), so the CI reflects both sources of variance.
    """
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if v.ndim == 1:
        v = v[None, :]
    n_s, n_d = v.shape
    s_idx = rng.integers(0, n_s, (n_boot, n_s))
    d_idx = rng.integers(0, n_d, (n_boot, n_d))
    boots = np.array([v[s_idx[b]][:, d_idx[b]].mean() for b in range(n_boot)])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)
