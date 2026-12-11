"""Hand-written actor-critic."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.distributions import Normal, TransformedDistribution
from torch.distributions.transforms import TanhTransform

from te_rl.agents.ac_gaussian import (
    ACAgent,
    GaussianActorCritic,
    RunningMeanStd,
    compute_gae,
    tanh_log_det_jacobian,
    train_ac,
)
from te_rl.env import load_env_config
from te_rl.problem import get_scenarios
from te_rl.utils import load_agent_config


def test_tanh_log_prob_matches_torch_transformed_distribution() -> None:
    torch.manual_seed(0)
    mu, std = torch.randn(4, 6), torch.rand(6) + 0.1
    u = torch.randn(4, 6) * 2.0
    base = Normal(mu, std)
    ours = GaussianActorCritic.log_prob(base, u)
    ref = TransformedDistribution(base, [TanhTransform(cache_size=1)]).log_prob(torch.tanh(u))
    torch.testing.assert_close(ours, ref.sum(-1), rtol=1e-4, atol=1e-4)


def test_log_det_jacobian_is_stable_for_large_inputs() -> None:
    u = torch.tensor([[50.0, -50.0, 0.0]])
    val = tanh_log_det_jacobian(u)
    assert torch.isfinite(val).all()


def test_gae_gamma_zero_is_bandit_advantage() -> None:
    r = np.array([[1.0], [2.0], [3.0]])
    v = np.array([[0.5], [0.5], [0.5]])
    adv, ret = compute_gae(r, v, np.array([10.0]), np.zeros(3, bool), np.zeros((3, 1)), 0.0, 0.95)
    np.testing.assert_allclose(adv, r - v)
    np.testing.assert_allclose(ret, r)


def test_gae_bootstraps_at_truncation_and_cuts_trace() -> None:
    r = np.ones((3, 1))
    v = np.zeros((3, 1))
    boundary = np.array([False, True, False])
    bval = np.array([[0.0], [7.0], [0.0]])
    adv, _ = compute_gae(r, v, np.array([100.0]), boundary, bval, gamma=0.5, lam=1.0)
    # step 2 (new day) bootstraps on last_value; step 1 on the final-obs value 7
    assert adv[2, 0] == pytest.approx(1 + 0.5 * 100.0)
    assert adv[1, 0] == pytest.approx(1 + 0.5 * 7.0)
    assert adv[0, 0] == pytest.approx(1 + 0.5 * 0.0 + 0.5 * adv[1, 0])


def test_running_mean_std_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(3.0, 2.0, (1000, 4))
    rms = RunningMeanStd((4,), epsilon=1e-12)
    for chunk in np.array_split(data, 7):
        rms.update(chunk)
    np.testing.assert_allclose(rms.mean, data.mean(0), rtol=1e-6)
    np.testing.assert_allclose(rms.var, data.var(0), rtol=1e-6)


def test_actions_bounded_and_deterministic_mode() -> None:
    agent = ACAgent(5, 3, load_agent_config("ac"), obs_clip=10.0)
    obs = np.random.default_rng(0).normal(size=(8, 5)).astype(np.float32)
    a = agent.act(obs, deterministic=False, generator=torch.Generator().manual_seed(0))
    assert np.all(np.abs(a) <= 1.0)
    np.testing.assert_array_equal(agent.act(obs, True), agent.act(obs, True))


def test_training_is_reproducible(toy6, tmp_path) -> None:
    cfg = {**load_agent_config("ac"), "eval_freq": 512}
    env_cfg = load_env_config()
    val = get_scenarios(toy6, "val", 1).subset(np.arange(2))
    curves = []
    for i in range(2):
        run = tmp_path / f"r{i}"
        run.mkdir()
        torch.manual_seed(0)
        train_ac(
            toy6,
            env_cfg,
            cfg,
            seed=3,
            run_dir=run,
            val_set=val,
            total_steps=1024,
            log=lambda _: None,
        )
        curves.append(
            [
                line.split(",")[3]
                for line in (run / "learning_curve.csv").read_text().splitlines()[1:]
            ]
        )
    assert curves[0] == curves[1]
