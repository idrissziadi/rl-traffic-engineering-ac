"""Metrics and statistics."""

from __future__ import annotations

import numpy as np

from te_rl.metrics import bootstrap_ci, day_metrics, holm, spike_reactions, wilcoxon_less
from te_rl.traffic import SpikeEvent


def test_day_metrics_basic() -> None:
    mlu = np.array([0.5, 1.2, 0.8, 1.0])
    splits = np.zeros((4, 2, 2))
    splits[:, :, 0] = 1.0
    splits[2] = [[0.0, 1.0], [1.0, 0.0]]
    m = day_metrics(
        mlu,
        np.zeros(4),
        splits,
        lp_mlu=np.full(4, 0.5),
        peak_mask=np.array([False, True, True, False]),
    )
    assert m["mean_mlu"] == np.mean(mlu)
    assert m["peak_mlu"] == 1.0
    assert m["frac_overload"] == 0.25
    assert np.isclose(m["gap_pct"], 100 * (0.875 / 0.5 - 1))
    # one pair changes fully (L1 = 2) at steps 1->2 and 2->3: mean over pairs 1.0, over steps 2/3
    assert np.isclose(m["churn"], 2.0 / 3.0)
    assert m["max_share"] == 1.0


def test_reaction_time_definition() -> None:
    lp = np.ones(10) * 0.5
    lp[3:7] = 0.8  # spike raises the LP MLU by 60 %
    mlu = lp.copy()
    mlu[3:5] = 1.2  # method needs 2 steps to adapt
    ev = [SpikeEvent(3, 7, (0,), 3.0)]
    (r,) = spike_reactions(mlu, lp, ev)
    assert r["impacting"] and r["resolved"] and r["reaction_steps"] == 2
    (r,) = spike_reactions(np.ones(10) * 2.0, lp, ev)
    assert not r["resolved"] and r["reaction_steps"] == 4  # censored at the duration


def test_wilcoxon_and_holm() -> None:
    rng = np.random.default_rng(0)
    y = rng.random(30) + 1.0
    assert wilcoxon_less(y - 0.5, y) < 1e-6
    assert wilcoxon_less(y + 0.5, y) > 0.99
    adj = holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])


def test_bootstrap_ci_contains_mean() -> None:
    v = np.random.default_rng(1).normal(1.0, 0.1, (5, 30))
    mean, lo, hi = bootstrap_ci(v, n_boot=500)
    assert lo < mean < hi
    assert hi - lo < 0.2
