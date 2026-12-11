"""Hand-written Gaussian actor-critic (PyTorch, CPU).

Design (see ``docs/hidden_aspects.md``):

* actor: MLP -> mean ``mu(s)``; a state-independent, learned and bounded ``log_std``;
  ``u ~ N(mu, sigma)``, executed action ``a = tanh(u)`` in ``[-1, 1]``, with the exact
  change-of-variables correction ``log pi(a) = log N(u) - sum log(1 - tanh(u)^2)``;
* critic: MLP -> ``V(s)``; separate optimiser and learning rate;
* synchronous batched rollouts of ``n_steps`` on ``n_envs`` days, GAE(lambda), correct
  bootstrap at truncation (end of day = time limit, not a terminal state);
* running observation normalisation (frozen at evaluation), advantage normalisation,
  entropy bonus, gradient clipping, orthogonal initialisation.

With ``gamma = 0`` the same code is a contextual bandit (REINFORCE with a learned
state-value baseline): the diagnostic variant of the ablation study.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from te_rl.env import BatchedTEEnv
from te_rl.evaluate import rollout_agent
from te_rl.problem import TEProblem
from te_rl.traffic import ScenarioSet
from te_rl.utils import CsvLogger

LOG_2 = math.log(2.0)
CURVE_HEADER = ["env_steps", "updates", "wall_s", "val_mean_mlu", "train_mean_mlu", "std"]


class RunningMeanStd:
    """Running mean/variance (parallel Welford update), as used for obs normalisation."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, batch: np.ndarray) -> None:
        b_mean, b_var, b_count = batch.mean(0), batch.var(0), batch.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray, clip: float) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.mean, self.var, self.count = np.asarray(d["mean"]), np.asarray(d["var"]), d["count"]


def mlp(in_dim: int, hidden: list[int], out_dim: int, out_gain: float) -> nn.Sequential:
    """Tanh MLP with orthogonal initialisation (gain sqrt(2) hidden, ``out_gain`` output)."""
    layers: list[nn.Module] = []
    dims = [in_dim, *hidden]
    for a, b in zip(dims[:-1], dims[1:], strict=True):
        lin = nn.Linear(a, b)
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
    out = nn.Linear(dims[-1], out_dim)
    nn.init.orthogonal_(out.weight, gain=out_gain)
    nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


def tanh_log_det_jacobian(u: torch.Tensor) -> torch.Tensor:
    """``sum log(1 - tanh(u)^2)`` computed stably as ``2 (log 2 - u - softplus(-2u))``."""
    return (2.0 * (LOG_2 - u - nn.functional.softplus(-2.0 * u))).sum(-1)


class GaussianActorCritic(nn.Module):
    """Actor (squashed Gaussian policy) and critic (state value)."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        hidden = list(cfg["hidden"])
        self.actor = mlp(obs_dim, hidden, act_dim, out_gain=0.01)
        self.critic = mlp(obs_dim, hidden, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(cfg["log_std_init"])))
        self.log_std_min = float(cfg["log_std_min"])
        self.log_std_max = float(cfg["log_std_max"])

    def std(self) -> torch.Tensor:
        return self.log_std.clamp(self.log_std_min, self.log_std_max).exp()

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.std())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    @staticmethod
    def log_prob(dist: torch.distributions.Normal, u: torch.Tensor) -> torch.Tensor:
        """Log-density of the squashed action ``tanh(u)``."""
        return dist.log_prob(u).sum(-1) - tanh_log_det_jacobian(u)


class ACAgent:
    """Training/inference wrapper: model, optimisers and observation normaliser."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: dict[str, Any], obs_clip: float) -> None:
        self.cfg = cfg
        self.model = GaussianActorCritic(obs_dim, act_dim, cfg)
        actor_params = [*self.model.actor.parameters(), self.model.log_std]
        self.opt_actor = torch.optim.Adam(actor_params, lr=float(cfg["lr_actor"]))
        self.opt_critic = torch.optim.Adam(
            self.model.critic.parameters(), lr=float(cfg["lr_critic"])
        )
        self.obs_rms = RunningMeanStd((obs_dim,))
        self.obs_clip = obs_clip
        self.normalize_obs = bool(cfg["normalize_obs"])

    def norm(self, obs: np.ndarray) -> np.ndarray:
        if not self.normalize_obs:
            return obs.astype(np.float32)
        return self.obs_rms.normalize(obs, self.obs_clip).astype(np.float32)

    @torch.no_grad()
    def act(
        self, obs: np.ndarray, deterministic: bool, generator: torch.Generator | None = None
    ) -> np.ndarray:
        """Actions in ``[-1, 1]`` for raw observations ``(N, obs_dim)`` (frozen normaliser)."""
        x = torch.as_tensor(self.norm(obs))
        mu = self.model.actor(x)
        if deterministic:
            return torch.tanh(mu).numpy()
        noise = torch.randn(mu.shape, generator=generator)
        return torch.tanh(mu + self.model.std() * noise).numpy()

    def state_dict(self) -> dict[str, Any]:
        return {"model": self.model.state_dict(), "obs_rms": self.obs_rms.state_dict()}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.model.load_state_dict(d["model"])
        self.obs_rms.load_state_dict(d["obs_rms"])


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    last_value: np.ndarray,
    boundary: np.ndarray,
    boundary_value: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE over a rollout of shape ``(n_steps, N)``.

    ``boundary[i]`` marks a truncation after step ``i``: the next value is then the critic's
    value of the true final observation (``boundary_value[i]``) and the advantage recursion
    is cut, because the following step belongs to a new day.
    """
    n = rewards.shape[0]
    adv = np.zeros_like(rewards)
    next_adv = np.zeros_like(last_value)
    for i in reversed(range(n)):
        if boundary[i]:
            next_v, next_adv = boundary_value[i], np.zeros_like(next_adv)
        else:
            next_v = values[i + 1] if i + 1 < n else last_value
        delta = rewards[i] + gamma * next_v - values[i]
        next_adv = delta + gamma * lam * next_adv
        adv[i] = next_adv
    return adv, adv + values


def train_ac(
    problem: TEProblem,
    env_cfg: dict[str, Any],
    cfg: dict[str, Any],
    seed: int,
    run_dir: Path,
    val_set: ScenarioSet,
    total_steps: int,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train the actor-critic; keep the checkpoint with the best validation MLU."""
    torch.manual_seed(seed)
    n_envs, n_steps = int(cfg["n_envs"]), int(cfg["n_steps"])
    gamma, lam = float(cfg["gamma"]), float(cfg["gae_lambda"])
    env = BatchedTEEnv(problem, env_cfg, n_envs, rng=np.random.default_rng(seed))
    agent = ACAgent(env.obs_dim, env.act_dim, cfg, float(env_cfg["obs_clip"]))
    model = agent.model

    curve = CsvLogger(run_dir / "learning_curve.csv", CURVE_HEADER)

    obs = env.reset()
    agent.obs_rms.update(obs)
    steps, updates, next_eval = 0, 0, 0
    best_val, best_step = math.inf, 0
    recent_mlu: list[float] = []
    t_start = time.perf_counter()
    eval_freq = int(cfg["eval_freq"])

    def evaluate(step: int) -> None:
        nonlocal best_val, best_step
        hist = rollout_agent(problem, val_set, env_cfg, lambda o: agent.act(o, True))
        val = float(hist["mlu"].mean())
        train_mlu = float(np.mean(recent_mlu)) if recent_mlu else float("nan")
        curve.write(
            [
                step,
                updates,
                round(time.perf_counter() - t_start, 3),
                val,
                train_mlu,
                float(model.std().mean().item()),
            ]
        )
        if val < best_val:
            best_val, best_step = val, step
            torch.save(agent.state_dict(), run_dir / "best.pt")
        recent_mlu.clear()

    while steps < total_steps:
        if steps >= next_eval:
            evaluate(steps)
            next_eval += eval_freq
        b_obs = np.zeros((n_steps, n_envs, env.obs_dim), dtype=np.float32)
        b_u = np.zeros((n_steps, n_envs, env.act_dim), dtype=np.float32)
        b_r = np.zeros((n_steps, n_envs))
        b_v = np.zeros((n_steps, n_envs))
        boundary = np.zeros(n_steps, dtype=bool)
        boundary_v = np.zeros((n_steps, n_envs))
        for i in range(n_steps):
            o = agent.norm(obs)
            with torch.no_grad():
                ot = torch.as_tensor(o)
                u = model.dist(ot).sample()
                v = model.value(ot)
            obs, r, truncated, info = env.step(torch.tanh(u).numpy())
            b_obs[i], b_u[i], b_r[i], b_v[i] = o, u.numpy(), r, v.numpy()
            recent_mlu.append(float(info["mlu"].mean()))
            if truncated:
                boundary[i] = True
                with torch.no_grad():
                    boundary_v[i] = model.value(torch.as_tensor(agent.norm(obs))).numpy()
                obs = env.reset()
            if agent.normalize_obs:
                agent.obs_rms.update(obs)
        with torch.no_grad():
            last_v = model.value(torch.as_tensor(agent.norm(obs))).numpy()
        adv, ret = compute_gae(b_r, b_v, last_v, boundary, boundary_v, gamma, lam)

        o_t = torch.as_tensor(b_obs.reshape(-1, env.obs_dim))
        u_t = torch.as_tensor(b_u.reshape(-1, env.act_dim))
        adv_t = torch.as_tensor(adv.reshape(-1), dtype=torch.float32)
        ret_t = torch.as_tensor(ret.reshape(-1), dtype=torch.float32)
        if cfg["normalize_advantages"]:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        dist = model.dist(o_t)
        logp = model.log_prob(dist, u_t)
        entropy = dist.entropy().sum(-1).mean()
        actor_loss = -(logp * adv_t).mean() - float(cfg["ent_coef"]) * entropy
        critic_loss = 0.5 * (model.value(o_t) - ret_t).pow(2).mean()

        agent.opt_actor.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(
            [*model.actor.parameters(), model.log_std], float(cfg["max_grad_norm"])
        )
        agent.opt_actor.step()
        agent.opt_critic.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(model.critic.parameters(), float(cfg["max_grad_norm"]))
        agent.opt_critic.step()

        steps += n_steps * n_envs
        updates += 1
    evaluate(steps)
    torch.save(agent.state_dict(), run_dir / "final.pt")
    log(f"best val MLU {best_val:.4f} at step {best_step}")
    return {
        "env_steps": steps,
        "updates": updates,
        "best_val_mlu": best_val,
        "best_step": best_step,
    }
