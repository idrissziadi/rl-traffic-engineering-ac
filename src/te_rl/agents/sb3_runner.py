"""Stable-Baselines3 agents (SAC, TD3, PPO) on the same environment, CPU only.

* Observations are normalised with ``VecNormalize`` (statistics saved with every
  checkpoint and frozen at evaluation); rewards are *not* normalised (``-MLU`` is already
  of order 1, and keeping raw rewards makes learning curves comparable).
* Model selection uses exactly the same rule as the hand-written AC: periodic
  deterministic evaluation on the validation days, best checkpoint kept.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from te_rl.agents.ac_gaussian import CURVE_HEADER
from te_rl.env import TrafficEngineeringEnv
from te_rl.evaluate import rollout_agent
from te_rl.problem import TEProblem, make_problem
from te_rl.traffic import ScenarioSet
from te_rl.utils import CsvLogger

ALGOS: dict[str, type[BaseAlgorithm]] = {"sac": SAC, "td3": TD3, "ppo": PPO}


def make_vec_env(
    problem: TEProblem, env_cfg: dict[str, Any], n_envs: int, seed: int, gamma: float
) -> VecNormalize:
    venv = DummyVecEnv([lambda: TrafficEngineeringEnv(problem, env_cfg) for _ in range(n_envs)])
    venv.seed(seed)
    return VecNormalize(
        venv, norm_obs=True, norm_reward=False, clip_obs=float(env_cfg["obs_clip"]), gamma=gamma
    )


def build_model(algo: str, venv: VecNormalize, acfg: dict[str, Any], seed: int) -> BaseAlgorithm:
    common = {
        "policy": "MlpPolicy",
        "env": venv,
        "seed": seed,
        "device": "cpu",
        "verbose": 0,
        "learning_rate": float(acfg["learning_rate"]),
        "gamma": float(acfg["gamma"]),
    }
    net = list(acfg["net_arch"])
    if algo == "sac":
        return SAC(
            **common,
            buffer_size=int(acfg["buffer_size"]),
            learning_starts=int(acfg["learning_starts"]),
            batch_size=int(acfg["batch_size"]),
            tau=float(acfg["tau"]),
            train_freq=int(acfg["train_freq"]),
            gradient_steps=int(acfg["gradient_steps"]),
            ent_coef=acfg["ent_coef"],
            target_entropy=acfg["target_entropy"],
            policy_kwargs={"net_arch": net},
        )
    if algo == "td3":
        dim = venv.action_space.shape[0]
        noise = NormalActionNoise(np.zeros(dim), float(acfg["action_noise_sigma"]) * np.ones(dim))
        return TD3(
            **common,
            buffer_size=int(acfg["buffer_size"]),
            learning_starts=int(acfg["learning_starts"]),
            batch_size=int(acfg["batch_size"]),
            tau=float(acfg["tau"]),
            train_freq=int(acfg["train_freq"]),
            gradient_steps=int(acfg["gradient_steps"]),
            action_noise=noise,
            policy_delay=int(acfg["policy_delay"]),
            policy_kwargs={"net_arch": net},
        )
    if algo == "ppo":
        return PPO(
            **common,
            n_steps=int(acfg["n_steps"]),
            batch_size=int(acfg["batch_size"]),
            n_epochs=int(acfg["n_epochs"]),
            gae_lambda=float(acfg["gae_lambda"]),
            clip_range=float(acfg["clip_range"]),
            ent_coef=float(acfg["ent_coef"]),
            policy_kwargs={
                "net_arch": {"pi": net, "vf": net},
                "log_std_init": float(acfg["log_std_init"]),
            },
        )
    raise ValueError(f"Unknown SB3 algorithm {algo!r}")


def sb3_act(
    model: BaseAlgorithm, venv: VecNormalize
) -> Callable[[np.ndarray, bool, Any], np.ndarray]:
    """Batch policy with frozen observation normalisation."""

    def act(obs: np.ndarray, deterministic: bool, _gen: Any = None) -> np.ndarray:
        action, _ = model.predict(venv.normalize_obs(obs), deterministic=deterministic)
        return np.asarray(action)

    return act


class ValidationCallback(BaseCallback):
    """Evaluate on validation days every ``eval_freq`` env steps; keep the best model."""

    def __init__(
        self,
        problem: TEProblem,
        env_cfg: dict[str, Any],
        val_set: ScenarioSet,
        run_dir: Path,
        eval_freq: int,
    ) -> None:
        super().__init__()
        self.problem, self.env_cfg, self.val_set = problem, env_cfg, val_set
        self.run_dir, self.eval_freq = run_dir, eval_freq
        self.next_eval = 0
        self.best_val, self.best_step = math.inf, 0
        self.recent: list[float] = []
        self.curve = CsvLogger(run_dir / "learning_curve.csv", CURVE_HEADER)
        self.t0 = time.perf_counter()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            self.recent.append(float(info["mlu"]))
        if self.num_timesteps >= self.next_eval:
            self.evaluate()
            self.next_eval += self.eval_freq
        return True

    def evaluate(self) -> None:
        venv: VecNormalize = self.model.get_env()
        act = sb3_act(self.model, venv)
        hist = rollout_agent(self.problem, self.val_set, self.env_cfg, lambda o: act(o, True))
        val = float(hist["mlu"].mean())
        train = float(np.mean(self.recent)) if self.recent else float("nan")
        updates = int(getattr(self.model, "_n_updates", 0))
        std = float("nan")
        if hasattr(self.model.policy, "log_std"):
            std = float(self.model.policy.log_std.exp().mean().item())
        self.curve.write(
            [self.num_timesteps, updates, round(time.perf_counter() - self.t0, 3), val, train, std]
        )
        self.recent.clear()
        if val < self.best_val:
            self.best_val, self.best_step = val, self.num_timesteps
            self.model.save(self.run_dir / "best.zip")
            venv.save(str(self.run_dir / "best_vecnormalize.pkl"))


def train_sb3(
    problem: TEProblem,
    cfg: dict[str, Any],
    seed: int,
    run_dir: Path,
    val_set: ScenarioSet,
    total_steps: int,
) -> dict[str, Any]:
    """Train a SB3 agent; returns a summary (budget, updates, best validation MLU)."""
    algo, acfg, env_cfg = cfg["algo"], cfg["agent"], cfg["env"]
    torch.manual_seed(seed)
    venv = make_vec_env(problem, env_cfg, int(acfg["n_envs"]), seed, float(acfg["gamma"]))
    model = build_model(algo, venv, acfg, seed)
    cb = ValidationCallback(problem, env_cfg, val_set, run_dir, int(acfg["eval_freq"]))
    model.learn(total_timesteps=total_steps, callback=cb)
    cb.evaluate()
    model.save(run_dir / "final.zip")
    venv.save(str(run_dir / "final_vecnormalize.pkl"))
    return {
        "env_steps": int(model.num_timesteps),
        "updates": int(getattr(model, "_n_updates", 0)),
        "best_val_mlu": cb.best_val,
        "best_step": cb.best_step,
    }


def load_sb3_actor(
    run_dir: Path, cfg: dict[str, Any], checkpoint: str = "best"
) -> Callable[[np.ndarray, bool, Any], np.ndarray]:
    """Load a saved SB3 model and its frozen VecNormalize statistics."""
    problem = make_problem(cfg["topo"])
    base = DummyVecEnv([lambda: TrafficEngineeringEnv(problem, cfg["env"])])
    venv = VecNormalize.load(str(run_dir / f"{checkpoint}_vecnormalize.pkl"), base)
    venv.training = False
    model = ALGOS[cfg["algo"]].load(run_dir / f"{checkpoint}.zip", device="cpu")
    return sb3_act(model, venv)
