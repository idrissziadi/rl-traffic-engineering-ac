"""Traffic-engineering environments.

* :class:`BatchedTEEnv` simulates ``N`` days in parallel with NumPy (used by the hand-written
  actor-critic and by every evaluation). All days share the same clock, so they are
  truncated simultaneously after ``T`` steps.
* :class:`TrafficEngineeringEnv` is the standard single-day Gymnasium environment (used by
  Stable-Baselines3 and ``check_env``). It delegates to a batch of size 1, so both share
  exactly the same dynamics, observation and reward code.

One step = one 15-minute interval: the agent sets split ratios, the demand of the step is
routed, the reward is ``-MLU``. A day is an episode, ended by truncation (the network keeps
running after midnight: it is a time limit, not a terminal state).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from te_rl.problem import ActionMapper, TEProblem
from te_rl.utils import CONFIG_DIR, deep_update, load_yaml

DEMAND_INFO_MODES = ("previous", "current")


def load_env_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load ``configs/env.yaml`` and merge optional overrides."""
    cfg = load_yaml(CONFIG_DIR / "env.yaml")
    return deep_update(cfg, overrides or {})


def smooth_max(util: np.ndarray, beta: float) -> np.ndarray:
    """Log-sum-exp soft maximum over the last axis (upper bound of the max)."""
    m = util.max(axis=-1, keepdims=True)
    return (m + np.log(np.exp(beta * (util - m)).sum(axis=-1, keepdims=True)) / beta)[..., 0]


class BatchedTEEnv:
    """``N`` synchronised TE days, fully vectorised."""

    def __init__(
        self,
        problem: TEProblem,
        cfg: dict[str, Any],
        n_envs: int,
        rng: np.random.Generator | None = None,
        strict: bool = False,
        record: bool = False,
    ) -> None:
        """
        Args:
            problem: the TE instance.
            cfg: environment configuration (``configs/env.yaml``).
            n_envs: number of parallel days.
            rng: generator used to sample training days (``reset()`` without demand).
            strict: form B only, apply strict OSPF/ECMP splitting instead of softmin.
            record: keep per-step splits/utilisation (for evaluation).
        """
        if cfg["demand_info"] not in DEMAND_INFO_MODES:
            raise ValueError(f"demand_info must be one of {DEMAND_INFO_MODES}")
        self.problem = problem
        self.core = problem.core
        self.cfg = cfg
        self.n_envs = n_envs
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.mapper = ActionMapper(self.core, cfg["action_form"], cfg)
        self.strict = strict
        self.record = record
        self.steps = problem.steps
        self.obs_dim = self.core.n_pairs + (self.core.n_arcs if cfg["include_prev_util"] else 0) + 2
        self.act_dim = self.mapper.dim
        self.t = 0
        self.demand = np.zeros((n_envs, self.steps + 2, self.core.n_od))

    # ------------------------------------------------------------------ reset
    def reset(self) -> np.ndarray:
        """Start ``N`` new training days sampled from the training distribution."""
        tr = self.cfg["train"]
        days = [
            self.problem.sample_train_day(self.rng, tuple(tr["load_range"]), tr["spike_prob"])[0]
            for _ in range(self.n_envs)
        ]
        return self.reset_with_demand(np.stack(days))

    def reset_with_demand(self, demand: np.ndarray) -> np.ndarray:
        """Start days with given demand arrays ``(N, T + 2, n_od)``."""
        if demand.shape[0] != self.n_envs:
            raise ValueError(f"Expected {self.n_envs} days, got {demand.shape[0]}")
        self.demand = np.asarray(demand, dtype=np.float64)
        self.t = 0
        init = np.broadcast_to(self.core.ecmp_k_splits(), (self.n_envs, *self.core.mask.shape))
        self.prev_splits = np.array(init)
        self.prev_util = self.core.utilization(self.demand[:, 0], self.prev_splits)
        if self.record:
            shape = (self.n_envs, self.steps)
            self.hist_splits = np.zeros((*shape, self.core.n_pairs, self.core.k))
            self.hist_util = np.zeros((*shape, self.core.n_arcs))
            self.hist_mlu = np.zeros(shape)
            self.hist_overflow = np.zeros(shape)
        return self._obs()

    # ------------------------------------------------------------------ step
    def observed_demand_row(self, t: int) -> int:
        """Row of the day array visible to the agent when deciding step ``t``."""
        return t + 1 if self.cfg["demand_info"] == "current" else t

    def _obs(self) -> np.ndarray:
        row = self.observed_demand_row(self.t)
        parts = [self.demand[:, row, self.core.active_idx] / self.problem.demand_norm]
        if self.cfg["include_prev_util"]:
            parts.append(self.prev_util)
        angle = 2.0 * np.pi * (self.t % self.steps) / self.steps
        clock = np.broadcast_to(np.array([np.sin(angle), np.cos(angle)]), (self.n_envs, 2))
        parts.append(clock)
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def splits_from_action(self, action: np.ndarray) -> np.ndarray:
        return self.mapper.to_splits(action, strict=self.strict)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        """Route step ``t`` with ``action`` ``(N, act_dim)``.

        Returns:
            next observation ``(N, obs_dim)`` (observation of step ``t + 1``; at truncation
            it is the bootstrap observation of the next day's first step), reward ``(N,)``,
            truncation flag (shared by all days) and an info dict of ``(N, ...)`` arrays.
        """
        splits = self.splits_from_action(np.asarray(action))
        return self.step_splits(splits)

    def step_splits(
        self, splits: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        """Same as :meth:`step` but with split ratios ``(N, P, K)`` given directly."""
        demand = self.demand[:, self.t + 1]
        load = self.core.loads(demand, splits)
        util = load / self.core.capacity
        mlu = util.max(axis=-1)
        overflow = np.clip(load - self.core.capacity, 0.0, None).sum(-1) / demand.sum(-1)
        churn = np.abs(splits - self.prev_splits).sum(-1).mean(-1)
        rcfg = self.cfg["reward"]
        if rcfg["type"] == "mlu":
            reward = -mlu
        elif rcfg["type"] == "smooth":
            reward = -smooth_max(util, float(rcfg["smooth_beta"]))
        else:
            raise ValueError(f"Unknown reward type {rcfg['type']!r}")
        reward = reward - rcfg["overflow_coef"] * overflow - rcfg["churn_coef"] * churn
        if self.record:
            self.hist_splits[:, self.t] = splits
            self.hist_util[:, self.t] = util
            self.hist_mlu[:, self.t] = mlu
            self.hist_overflow[:, self.t] = overflow
        info = {"mlu": mlu, "overflow": overflow, "churn": churn, "splits": splits, "util": util}
        self.prev_util = util
        self.prev_splits = splits
        self.t += 1
        truncated = self.t >= self.steps
        return self._obs(), reward, truncated, info


class TrafficEngineeringEnv(gym.Env):
    """Single-day Gymnasium environment (one episode = one simulated day).

    Without ``scenarios``, every ``reset`` samples a fresh training day (random load level
    and spike regime) from ``self.np_random``. With ``scenarios``, days are replayed in
    order (or the one given by ``options={"day_index": i}``).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        problem: TEProblem,
        cfg: dict[str, Any],
        scenarios: Any | None = None,
        strict: bool = False,
    ) -> None:
        super().__init__()
        self.problem = problem
        self.cfg = cfg
        self.scenarios = scenarios
        self._inner = BatchedTEEnv(problem, cfg, n_envs=1, strict=strict)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._inner.obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self._inner.act_dim,), dtype=np.float32
        )
        self._next_day = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        if self.scenarios is not None:
            idx = int(options.get("day_index", self._next_day))
            self._next_day = (idx + 1) % self.scenarios.n_days
            demand = self.scenarios.demand[idx : idx + 1]
        else:
            tr = self.cfg["train"]
            day, _ = self.problem.sample_train_day(
                self.np_random, tuple(tr["load_range"]), tr["spike_prob"]
            )
            demand = day[None]
        obs = self._inner.reset_with_demand(demand)
        return obs[0], {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, truncated, info = self._inner.step(np.asarray(action)[None])
        info1 = {k: v[0] for k, v in info.items()}
        return obs[0], float(reward[0]), False, bool(truncated), info1
