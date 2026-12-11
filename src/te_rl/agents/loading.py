"""Load a trained run (hand-written AC or Stable-Baselines3) behind one policy interface."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from te_rl.env import BatchedTEEnv
from te_rl.problem import make_problem
from te_rl.traffic import ScenarioSet

TIMING_DECISIONS = 1000
TIMING_WARMUP = 50

ALGO_LABELS = {"ac": "AC", "sac": "SAC", "td3": "TD3", "ppo": "PPO"}
FORM_LABELS = {"paths": "parts", "weights": "poids"}


def method_label(cfg: dict[str, Any]) -> str:
    """Display name, e.g. ``AC-parts`` or ``SAC-poids[gamma0]``."""
    label = f"{ALGO_LABELS[cfg['algo']]}-{FORM_LABELS[cfg['env']['action_form']]}"
    variant = cfg.get("variant", "main")
    return label if variant == "main" else f"{label}[{variant}]"


class Policy:
    """A trained policy: raw observation batch -> action batch in ``[-1, 1]``."""

    def __init__(
        self, run_dir: Path, cfg: dict[str, Any], act: Callable[[np.ndarray, bool, Any], np.ndarray]
    ) -> None:
        self.run_dir = run_dir
        self.cfg = cfg
        self.env_cfg = cfg["env"]
        self.label = method_label(cfg)
        self._act = act

    def act_fn(self, deterministic: bool, seed: int = 0) -> Callable[[np.ndarray], np.ndarray]:
        # AC samples with this generator; SB3 samples with torch's global RNG, seeded once here.
        gen = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        return lambda obs: self._act(obs, deterministic, gen)

    def inference_timing(self, sset: ScenarioSet) -> dict[str, float]:
        """Wall time of one routing decision (batch of 1, one thread, after warm-up).

        Includes observation normalisation, the network forward pass and the mapping
        from action to split ratios, i.e. everything between "state known" and "splits
        ready" (like the LP timing, which includes building the LP).
        """
        problem = make_problem(self.cfg["topo"])
        env = BatchedTEEnv(problem, self.env_cfg, n_envs=1)
        obs = env.reset_with_demand(sset.demand[:1])
        act = self.act_fn(deterministic=True)
        torch.set_num_threads(1)
        for _ in range(TIMING_WARMUP):
            env.splits_from_action(act(obs))
        times = []
        for _ in range(TIMING_DECISIONS):
            t0 = time.perf_counter()
            env.splits_from_action(act(obs))
            times.append(time.perf_counter() - t0)
        return {
            "infer_median_ms": 1e3 * float(np.median(times)),
            "infer_p95_ms": 1e3 * float(np.percentile(times, 95)),
        }


def load_policy(run_dir: str | Path, checkpoint: str = "best") -> Policy:
    """Load the best-on-validation (default) or final checkpoint of a run."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    cfg = meta["config"]
    if cfg["algo"] == "ac":
        from te_rl.agents.ac_gaussian import ACAgent

        state = torch.load(run_dir / f"{checkpoint}.pt", weights_only=False)
        obs_dim = len(state["obs_rms"]["mean"])
        act_dim = state["model"]["log_std"].shape[0]
        agent = ACAgent(obs_dim, act_dim, cfg["agent"], float(cfg["env"]["obs_clip"]))
        agent.load_state_dict(state)
        agent.model.eval()
        return Policy(run_dir, cfg, lambda o, det, gen: agent.act(o, det, gen))
    from te_rl.agents.sb3_runner import load_sb3_actor

    return Policy(run_dir, cfg, load_sb3_actor(run_dir, cfg, checkpoint))
