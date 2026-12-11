"""Evaluation pipeline shared by baselines and agents.

Every method is reduced to a ``(D, T, P, K)`` array of applied split ratios on the same
frozen scenario set; the per-step MLU / overflow and all metrics are then computed by the
same code, which guarantees a like-for-like comparison.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from te_rl import baselines
from te_rl.env import BatchedTEEnv
from te_rl.metrics import day_metrics, spike_reactions
from te_rl.problem import TEProblem, make_problem
from te_rl.traffic import ScenarioSet, day_rows
from te_rl.utils import DATA_DIR, atomic_save

ActFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class LPSolutions:
    """Per-step LP solutions for rows ``0..T`` of every day (row r = step r - 1).

    The clairvoyant oracle of step t uses row ``t + 1``; LP(t-1) applies row ``t``.
    """

    splits: np.ndarray  # (D, T + 1, P, K)
    mlu: np.ndarray  # (D, T + 1) optimal MLU of each row's own demand
    solve_time: np.ndarray  # (D, T + 1) seconds per two-stage solve

    @property
    def oracle_splits(self) -> np.ndarray:
        return self.splits[:, 1:]

    @property
    def oracle_mlu(self) -> np.ndarray:
        return self.mlu[:, 1:]

    @property
    def lag_splits(self) -> np.ndarray:
        return self.splits[:, :-1]


def default_jobs() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def _lp_worker(args: tuple[str, bool, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import time

    name, ood, demand = args
    problem = make_problem(name, ood=ood)
    lp = baselines.PathLP(problem.core, two_stage=True)
    splits, mlu, times = [], [], []
    for day in demand:
        rows_s, rows_m, rows_t = [], [], []
        for row in day[:-1]:  # rows 0..T
            t0 = time.perf_counter()
            s, m = lp.solve(row)
            rows_t.append(time.perf_counter() - t0)
            rows_s.append(s)
            rows_m.append(m)
        splits.append(np.stack(rows_s))
        mlu.append(np.array(rows_m))
        times.append(np.array(rows_t))
    return np.stack(splits), np.stack(mlu), np.stack(times)


def _greedy_worker(args: tuple[str, bool, np.ndarray]) -> np.ndarray:
    name, ood, demand = args
    core = make_problem(name, ood=ood).core
    # rows 0..T-1 = demand observed one step late
    return np.stack([baselines.greedy_day(core, day[:-2]) for day in demand])


def _chunks(arr: np.ndarray, n: int) -> list[np.ndarray]:
    return [c for c in np.array_split(arr, n) if len(c)]


def _cache_key(problem: TEProblem, sset: ScenarioSet, tag: str) -> str:
    h = hashlib.sha1(sset.demand.tobytes())
    h.update(json.dumps([problem.topo_cfg, tag], sort_keys=True).encode())
    return h.hexdigest()[:12]


def compute_lp(problem: TEProblem, sset: ScenarioSet, n_jobs: int | None = None) -> LPSolutions:
    """Solve the per-step LP on every row of every day (parallel, cached on disk)."""
    path = DATA_DIR / "lp" / f"{problem.name}_{sset.split}_{_cache_key(problem, sset, 'lp')}.npz"
    if path.exists():
        z = np.load(path)
        return LPSolutions(z["splits"], z["mlu"], z["solve_time"])
    n_jobs = n_jobs or default_jobs()
    tasks = [(problem.name, problem.ood, c) for c in _chunks(sset.demand, n_jobs * 4)]
    with ProcessPoolExecutor(n_jobs) as ex:
        parts = list(ex.map(_lp_worker, tasks))
    sol = LPSolutions(
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )
    atomic_save(
        path,
        lambda tmp: np.savez_compressed(
            tmp, splits=sol.splits, mlu=sol.mlu, solve_time=sol.solve_time
        ),
    )
    return sol


def compute_greedy(problem: TEProblem, sset: ScenarioSet, n_jobs: int | None = None) -> np.ndarray:
    """Greedy splits ``(D, T, P, K)`` on previous-step demand (parallel, cached)."""
    key = _cache_key(problem, sset, "greedy")
    path = DATA_DIR / "greedy" / f"{problem.name}_{sset.split}_{key}.npy"
    if path.exists():
        return np.load(path)
    n_jobs = n_jobs or default_jobs()
    tasks = [(problem.name, problem.ood, c) for c in _chunks(sset.demand, n_jobs * 4)]
    with ProcessPoolExecutor(n_jobs) as ex:
        out = np.concatenate(list(ex.map(_greedy_worker, tasks)))
    atomic_save(path, lambda tmp: np.save(tmp, out))
    return out


def route(problem: TEProblem, demand_rows: np.ndarray, splits: np.ndarray) -> dict[str, np.ndarray]:
    """Route ``(..., T, n_od)`` demand with ``(..., T, P, K)`` (or broadcastable) splits."""
    core = problem.core
    load = core.loads(demand_rows, splits)
    util = load / core.capacity
    overflow = np.clip(load - core.capacity, 0.0, None).sum(-1) / demand_rows.sum(-1)
    return {"mlu": util.max(-1), "overflow": overflow, "util": util}


def peak_mask(problem: TEProblem) -> np.ndarray:
    thr = problem.traffic_cfg["diurnal"]["peak_threshold"]
    return problem.generator.profile >= thr


def baseline_splits(
    problem: TEProblem, sset: ScenarioSet, lp: LPSolutions, greedy: np.ndarray | None
) -> dict[str, np.ndarray]:
    """Split arrays ``(D, T, P, K)`` (or broadcastable ``(P, K)``) of every baseline."""
    core = problem.core
    nominal = problem if not problem.ood else make_problem(problem.name, ood=False)
    static, _ = baselines.PathLP(core).solve(nominal.base_od)
    out = {
        "SP": baselines.sp_splits(core),
        "ECMP-K": baselines.ecmp_k_splits(core),
        "ECMP-min": baselines.ecmp_min_splits(core),
        "OSPF-InvCap": baselines.invcap_splits(core),
        "LP-static": static,
        "LP(t-1)": lp.lag_splits,
        "LP-oracle": lp.oracle_splits,
    }
    if greedy is not None:
        out["Greedy(t-1)"] = greedy
    return out


def metrics_frames(
    problem: TEProblem,
    sset: ScenarioSet,
    lp: LPSolutions,
    method: str,
    splits: np.ndarray,
    mlu: np.ndarray,
    overflow: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-day metric rows and per-spike reaction rows of one method."""
    extra = extra or {}
    T = problem.steps
    splits = np.broadcast_to(splits, (sset.n_days, T, *problem.core.mask.shape))
    pmask = peak_mask(problem)
    day_rows_out, spike_rows = [], []
    for d in range(sset.n_days):
        base = {
            "topo": problem.name,
            "split": sset.split,
            "day": d,
            "load": float(sset.load[d]),
            "spiky": bool(sset.spiky[d]),
            "method": method,
            **extra,
        }
        m = day_metrics(mlu[d], overflow[d], splits[d], lp.oracle_mlu[d], pmask)
        day_rows_out.append({**base, **m})
        for r in spike_reactions(mlu[d], lp.oracle_mlu[d], sset.events[d]):
            spike_rows.append({**base, **r})
    return pd.DataFrame(day_rows_out), pd.DataFrame(spike_rows)


def evaluate_baselines(
    problem: TEProblem, sset: ScenarioSet, n_jobs: int | None = None, with_greedy: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, LPSolutions, dict[str, np.ndarray]]:
    """Evaluate every baseline on a scenario set."""
    lp = compute_lp(problem, sset, n_jobs)
    greedy = compute_greedy(problem, sset, n_jobs) if with_greedy else None
    rows = day_rows(sset.demand)
    frames, spikes = [], []
    all_splits = baseline_splits(problem, sset, lp, greedy)
    for name, splits in all_splits.items():
        r = route(problem, rows, splits)
        f, s = metrics_frames(
            problem, sset, lp, name, splits, r["mlu"], r["overflow"], {"family": "baseline"}
        )
        frames.append(f)
        spikes.append(s)
    return pd.concat(frames), pd.concat(spikes), lp, all_splits


def rollout_agent(
    problem: TEProblem,
    sset: ScenarioSet,
    env_cfg: dict[str, Any],
    act_fn: ActFn,
    strict: bool = False,
) -> dict[str, np.ndarray]:
    """Run a policy on every day of ``sset`` in parallel; returns per-step histories."""
    env = BatchedTEEnv(problem, env_cfg, n_envs=sset.n_days, strict=strict, record=True)
    obs = env.reset_with_demand(sset.demand)
    done = False
    while not done:
        obs, _, done, _ = env.step(act_fn(obs))
    return {
        "splits": env.hist_splits,
        "mlu": env.hist_mlu,
        "overflow": env.hist_overflow,
        "util": env.hist_util,
    }


def evaluate_agent(
    problem: TEProblem,
    sset: ScenarioSet,
    lp: LPSolutions,
    env_cfg: dict[str, Any],
    act_fn: ActFn,
    method: str,
    extra: dict[str, Any],
    strict: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate a policy with the same metrics as the baselines."""
    hist = rollout_agent(problem, sset, env_cfg, act_fn, strict)
    f, s = metrics_frames(
        problem,
        sset,
        lp,
        method,
        hist["splits"],
        hist["mlu"],
        hist["overflow"],
        {"family": "agent", **extra},
    )
    return f, s, hist
