"""Environment: action mapping, loads, observation, reward, Gymnasium API."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gym_check_env

from te_rl.env import BatchedTEEnv, TrafficEngineeringEnv, load_env_config, smooth_max
from te_rl.paths import invcap_incidence
from te_rl.problem import ActionMapper, masked_softmax


@pytest.mark.parametrize("form", ["paths", "weights"])
@pytest.mark.parametrize("strict", [False, True])
def test_splits_sum_to_one_and_respect_mask(toy6, env_cfg, form, strict) -> None:
    mapper = ActionMapper(toy6.core, form, env_cfg)
    rng = np.random.default_rng(0)
    for scale in (0.1, 1.0, 1e6):
        a = rng.normal(0.0, scale, (32, mapper.dim))
        x = mapper.to_splits(a, strict=strict and form == "weights")
        assert np.all(np.isfinite(x))
        np.testing.assert_allclose(x.sum(-1), 1.0, atol=1e-12)
        assert np.all(x[:, ~toy6.core.mask] == 0.0)
        assert np.all(x >= 0.0)


def test_action_dimensions(abilene10, env_cfg) -> None:
    c = abilene10.core
    assert ActionMapper(c, "paths", env_cfg).dim == c.n_pairs * c.k
    assert ActionMapper(c, "weights", env_cfg).dim == c.n_arcs


def test_masked_softmax_translation_invariance() -> None:
    logits = np.array([[1.0, 2.0, 3.0]])
    mask = np.array([[True, True, False]])
    np.testing.assert_allclose(masked_softmax(logits, mask), masked_softmax(logits + 50.0, mask))
    assert masked_softmax(logits, mask)[0, 2] == 0.0


def test_strict_weights_equal_split_on_ties(toy6, env_cfg) -> None:
    mapper = ActionMapper(toy6.core, "weights", env_cfg)
    x = mapper.to_splits(np.zeros(mapper.dim), strict=True)  # all weights 1 -> hop count
    hops = np.where(toy6.core.mask, toy6.core.hops, 10**9)
    expected = (hops == hops.min(-1, keepdims=True)).astype(float)
    np.testing.assert_allclose(x, expected / expected.sum(-1, keepdims=True))


def test_loads_match_manual_computation(toy6, day) -> None:
    core = toy6.core
    rng = np.random.default_rng(1)
    splits = masked_softmax(rng.normal(size=core.mask.shape), core.mask)
    d = day[5]
    manual = np.zeros(core.n_arcs)
    for od in range(core.n_od):
        if od in core.active_idx:
            p = int(np.where(core.active_idx == od)[0][0])
            for k in range(core.k):
                manual += d[od] * splits[p, k] * toy6.paths.incidence[od, k]
        else:
            manual += d[od] * invcap_incidence(toy6.topo, toy6.paths.od_pairs)[od]
    np.testing.assert_allclose(core.loads(d, splits), manual)
    # total load = sum over pairs of demand x path length
    np.testing.assert_allclose(manual.sum(), _volume_hops(toy6, d, splits))


def _volume_hops(pb, d, splits) -> float:
    core = pb.core
    act = (d[core.active_idx, None] * splits * core.hops).sum()
    bg_hops = invcap_incidence(pb.topo, pb.paths.od_pairs)[core.bg_idx].sum(-1)
    bg = (d[core.bg_idx] * bg_hops).sum()
    return float(act + bg)


def test_smooth_max_bounds() -> None:
    u = np.random.default_rng(0).random((5, 18))
    s = smooth_max(u, 20.0)
    assert np.all(s >= u.max(-1)) and np.all(s <= u.max(-1) + np.log(18) / 20.0 + 1e-12)


@pytest.mark.parametrize("mode", ["previous", "current"])
def test_observation_information_mode(toy6, day, mode) -> None:
    cfg = load_env_config({"demand_info": mode})
    env = BatchedTEEnv(toy6, cfg, n_envs=1)
    obs = env.reset_with_demand(day[None])
    row = 0 if mode == "previous" else 1
    seen = obs[0, : toy6.core.n_pairs] * toy6.demand_norm
    np.testing.assert_allclose(seen, day[row, toy6.core.active_idx], rtol=1e-5)


def test_episode_truncates_and_rewards_minus_mlu(toy6, env_cfg, day) -> None:
    env = BatchedTEEnv(toy6, env_cfg, n_envs=1)
    env.reset_with_demand(day[None])
    ecmp = toy6.core.ecmp_k_splits()[None]
    for t in range(toy6.steps):
        _, r, trunc, info = env.step_splits(ecmp)
        np.testing.assert_allclose(r, -toy6.core.mlu(day[t + 1], ecmp[0]))
        assert trunc == (t == toy6.steps - 1)


def test_prev_util_is_causal(toy6, env_cfg, day) -> None:
    env = BatchedTEEnv(toy6, env_cfg, n_envs=1)
    env.reset_with_demand(day[None])
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (1, env.act_dim))
    obs, _, _, info = env.step(a)
    e0 = toy6.core.n_pairs
    np.testing.assert_allclose(obs[0, e0 : e0 + toy6.core.n_arcs], info["util"][0], rtol=1e-5)


def test_batched_env_matches_gym_env(toy6, env_cfg) -> None:
    rng = np.random.default_rng(0)
    gym_env = TrafficEngineeringEnv(toy6, env_cfg)
    obs0, _ = gym_env.reset(seed=3)
    demand = gym_env._inner.demand.copy()
    batched = BatchedTEEnv(toy6, env_cfg, n_envs=2)
    bobs = batched.reset_with_demand(np.repeat(demand, 2, axis=0))
    np.testing.assert_array_equal(obs0, bobs[0])
    for _ in range(10):
        a = rng.uniform(-1, 1, gym_env.action_space.shape).astype(np.float32)
        o1, r1, *_ = gym_env.step(a)
        o2, r2, *_ = batched.step(np.stack([a, a]))
        np.testing.assert_allclose(o1, o2[1], rtol=1e-6)
        assert r1 == pytest.approx(r2[1])


def test_gym_env_deterministic_with_seed(toy6, env_cfg) -> None:
    def rollout(seed: int) -> list[float]:
        env = TrafficEngineeringEnv(toy6, env_cfg)
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return [env.step(env.action_space.sample())[1] for _ in range(20)]

    assert rollout(5) == rollout(5)
    assert rollout(5) != rollout(6)


def test_gym_env_truncation_flags(toy6, env_cfg) -> None:
    env = TrafficEngineeringEnv(toy6, env_cfg)
    env.reset(seed=0)
    for t in range(toy6.steps):
        _, _, term, trunc, _ = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert term is False
        assert trunc == (t == toy6.steps - 1)


@pytest.mark.parametrize("form", ["paths", "weights"])
def test_check_env_gymnasium_and_sb3(toy6, form) -> None:
    from stable_baselines3.common.env_checker import check_env as sb3_check_env

    env = TrafficEngineeringEnv(toy6, load_env_config({"action_form": form}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gym_check_env(env, skip_render_check=True)
        sb3_check_env(TrafficEngineeringEnv(toy6, load_env_config({"action_form": form})))


def test_extreme_actions_never_nan(abilene10) -> None:
    for form in ("paths", "weights"):
        env = BatchedTEEnv(abilene10, load_env_config({"action_form": form}), n_envs=3)
        env.reset()
        for a in (1e9, -1e9, 0.0):
            obs, r, _, _ = env.step(np.full((3, env.act_dim), a))
            assert np.all(np.isfinite(obs)) and np.all(np.isfinite(r))
