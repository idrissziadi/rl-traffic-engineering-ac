"""Reference routings and LP oracle."""

from __future__ import annotations

import numpy as np
import pytest

from te_rl import baselines
from te_rl.traffic import day_rows


@pytest.fixture(scope="module")
def rows(toy6) -> np.ndarray:
    demand, _ = toy6.generator.generate_day(
        np.random.default_rng(4), toy6.scale_for_load(1.1), True
    )
    return day_rows(demand)


def test_static_baselines_are_valid(toy6) -> None:
    core = toy6.core
    for fn in (
        baselines.sp_splits,
        baselines.ecmp_k_splits,
        baselines.ecmp_min_splits,
        baselines.invcap_splits,
    ):
        x = fn(core)
        np.testing.assert_allclose(x.sum(-1), 1.0)
        assert np.all(x[~core.mask] == 0)


def test_ecmp_k_is_uniform(toy6) -> None:
    x = baselines.ecmp_k_splits(toy6.core)
    for p in range(toy6.core.n_pairs):
        valid = x[p, toy6.core.mask[p]]
        np.testing.assert_allclose(valid, 1.0 / valid.size)


def test_sp_uses_first_path_only(toy6) -> None:
    x = baselines.sp_splits(toy6.core)
    assert np.all(x[:, 0] == 1.0) and np.all(x[:, 1:] == 0.0)


@pytest.mark.parametrize("two_stage", [False, True])
def test_lp_is_lower_bound_at_every_step(toy6, rows, two_stage) -> None:
    core = toy6.core
    lp = baselines.PathLP(core, two_stage=two_stage)
    splits, theta = lp.solve_rows(rows[::6])
    np.testing.assert_allclose(core.mlu(rows[::6], splits), theta, rtol=1e-5)
    for ref in (
        baselines.sp_splits(core),
        baselines.ecmp_k_splits(core),
        baselines.invcap_splits(core),
    ):
        assert np.all(theta <= core.mlu(rows[::6], ref) + 1e-9)
    assert np.all(splits[:, ~core.mask] == 0)
    np.testing.assert_allclose(splits.sum(-1), 1.0)


def test_lp_beats_random_splits(toy6, rows) -> None:
    core = toy6.core
    rng = np.random.default_rng(0)
    _, theta = baselines.PathLP(core).solve(rows[40])
    for _ in range(50):
        x = rng.dirichlet(np.ones(core.k), core.n_pairs) * core.mask
        x /= x.sum(-1, keepdims=True)
        assert theta <= core.mlu(rows[40], x) + 1e-9


def test_greedy_never_worse_than_its_start(toy6, rows) -> None:
    core = toy6.core
    start = baselines.ecmp_k_splits(core)
    x = baselines.greedy_splits(core, rows[50], start)
    np.testing.assert_allclose(x.sum(-1), 1.0)
    assert core.mlu(rows[50], x) <= core.mlu(rows[50], start) + 1e-12


def test_mcf_lower_bounds_path_lp(toy6, rows) -> None:
    for t in (10, 50, 80):
        mcf = baselines.mcf_edge_lp(toy6.core, rows[t], toy6.topo.nodes, toy6.topo.arcs)
        _, theta = baselines.PathLP(toy6.core).solve(rows[t])
        assert mcf <= theta + 1e-7
