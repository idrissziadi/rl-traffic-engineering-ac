"""Evaluate baselines and trained agents on the frozen scenario sets; write CSV files.

Usage:
    python scripts/evaluate.py baselines [--quick]
    python scripts/evaluate.py agents --runs-dir runs/main [--quick]

All figures and tables of the report are then produced from these CSV files only
(``scripts/make_figures.py``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from te_rl import baselines
from te_rl.evaluate import (
    LPSolutions,
    compute_lp,
    evaluate_agent,
    evaluate_baselines,
    route,
)
from te_rl.problem import TEProblem, get_scenarios, make_problem
from te_rl.traffic import ScenarioSet, day_rows
from te_rl.utils import RESULTS_DIR, RUNS_DIR

TOPOLOGIES = ("toy6", "abilene10")
QUICK_DAYS = {"test": 3, "ood": 3}
REP_LOAD = 0.9  # load level of the representative day used for time-series figures
MCF_DAYS_PER_CELL = 3
MCF_STEP_STRIDE = 8
TIMING_DECISIONS = 300


def out_dir(quick: bool) -> Path:
    d = RESULTS_DIR / ("quick" if quick else "") / "csv"
    d.mkdir(parents=True, exist_ok=True)
    return d


def scenario_sets(topo: str, quick: bool) -> list[tuple[TEProblem, ScenarioSet]]:
    """(problem, scenarios) for the nominal test split and the OOD split."""
    nominal = make_problem(topo)
    ood = make_problem(topo, ood=True)
    days = QUICK_DAYS if quick else {}
    return [
        (nominal, get_scenarios(nominal, "test", days.get("test"))),
        (ood, get_scenarios(ood, "ood", days.get("ood"))),
    ]


def representative_day(sset: ScenarioSet) -> int:
    """First spiky test day at the representative load (fixed rule, no cherry-picking)."""
    idx = np.flatnonzero(np.isclose(sset.load, REP_LOAD) & sset.spiky)
    return int(idx[0])


def export_topology(problem: TEProblem, out: Path) -> None:
    """Node layout and arc list for the network figure."""
    g = nx.Graph(problem.topo.graph.to_undirected())
    pos = nx.kamada_kawai_layout(g)
    nodes = pd.DataFrame(
        [{"topo": problem.name, "node": n, "x": pos[n][0], "y": pos[n][1]} for n in g.nodes]
    )
    arcs = pd.DataFrame(
        [
            {"topo": problem.name, "arc": i, "u": u, "v": v, "capacity": c}
            for i, ((u, v), c) in enumerate(
                zip(problem.topo.arcs, problem.topo.capacity, strict=True)
            )
        ]
    )
    nodes.to_csv(out / f"topology_nodes_{problem.name}.csv", index=False)
    arcs.to_csv(out / f"topology_arcs_{problem.name}.csv", index=False)


def export_problem_info(problems: list[TEProblem], out: Path, env_dims: bool = True) -> None:
    rows = []
    for pb in problems:
        c = pb.core
        rows.append(
            {
                "topo": pb.name,
                "nodes": pb.topo.n_nodes,
                "links": pb.topo.n_links,
                "arcs": c.n_arcs,
                "od_pairs": c.n_od,
                "controlled_pairs": c.n_pairs,
                "k_paths": c.k,
                "pairs_with_k_paths": int((c.mask.sum(-1) == c.k).sum()),
                "controlled_share": pb.active_share(),
                "dim_action_paths": c.n_pairs * c.k,
                "dim_action_weights": c.n_arcs,
                "unit_mlu": pb.unit_mlu,
                "cap_min": float(pb.topo.capacity.min()),
                "cap_max": float(pb.topo.capacity.max()),
            }
        )
    pd.DataFrame(rows).to_csv(out / "problem_info.csv", index=False)


def lp_timing(problem: TEProblem, sset: ScenarioSet) -> dict[str, float]:
    """Wall time of one LP decision (single process, after warm-up)."""
    rows = day_rows(sset.demand).reshape(-1, problem.core.n_od)
    rng = np.random.default_rng(0)
    pick = rows[rng.choice(len(rows), TIMING_DECISIONS, replace=False)]
    out = {}
    for two_stage in (False, True):
        lp = baselines.PathLP(problem.core, two_stage=two_stage)
        lp.solve(pick[0])
        times = []
        for d in pick:
            t0 = time.perf_counter()
            lp.solve(d)
            times.append(time.perf_counter() - t0)
        key = "lp2" if two_stage else "lp1"
        out[f"{key}_median_ms"] = 1e3 * float(np.median(times))
        out[f"{key}_p95_ms"] = 1e3 * float(np.percentile(times, 95))
    return out


def mcf_gap(problem: TEProblem, sset: ScenarioSet, lp: LPSolutions) -> pd.DataFrame:
    """Path-restricted LP vs. arc-based MCF on a subsample of steps."""
    rows = []
    for load in np.unique(sset.load):
        days = np.flatnonzero(np.isclose(sset.load, load))[:MCF_DAYS_PER_CELL]
        for d in days:
            for t in range(0, problem.steps, MCF_STEP_STRIDE):
                mcf = baselines.mcf_edge_lp(
                    problem.core, sset.demand[d, t + 1], problem.topo.nodes, problem.topo.arcs
                )
                rows.append(
                    {
                        "topo": problem.name,
                        "load": load,
                        "day": d,
                        "step": t,
                        "mcf_mlu": mcf,
                        "path_lp_mlu": lp.oracle_mlu[d, t],
                    }
                )
    return pd.DataFrame(rows)


def cmd_baselines(args: argparse.Namespace) -> None:
    out = out_dir(args.quick)
    frames, spikes, ts, util_rows, timing, mcf = [], [], [], [], [], []
    problems = []
    for topo in args.topos:
        for problem, sset in scenario_sets(topo, args.quick):
            t0 = time.perf_counter()
            f, s, lp, all_splits = evaluate_baselines(problem, sset, n_jobs=args.jobs)
            frames.append(f)
            spikes.append(s)
            print(
                f"[{topo}/{sset.split}] {sset.n_days} days, baselines in "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            if sset.split != "test":
                continue
            problems.append(problem)
            export_topology(problem, out)
            d = representative_day(sset)
            rows = day_rows(sset.demand[d])
            for name, splits in all_splits.items():
                sp = splits[d] if splits.ndim == 4 else splits
                r = route(problem, rows, sp)
                for t in range(problem.steps):
                    ts.append(
                        {"topo": topo, "day": d, "step": t, "method": name, "mlu": r["mlu"][t]}
                    )
                if name in ("ECMP-K", "LP-oracle", "SP", "OSPF-InvCap"):
                    for t in range(problem.steps):
                        for e in range(problem.core.n_arcs):
                            util_rows.append(
                                {
                                    "topo": topo,
                                    "method": name,
                                    "step": t,
                                    "arc": e,
                                    "util": r["util"][t, e],
                                }
                            )
            for ev in sset.events[d]:
                ts.append(
                    {
                        "topo": topo,
                        "day": d,
                        "step": -1,
                        "method": "_spike",
                        "mlu": np.nan,
                        "start": ev.start,
                        "end": ev.end,
                        "multiplier": ev.multiplier,
                    }
                )
            timing.append(
                {
                    "topo": topo,
                    **lp_timing(problem, sset),
                    "lp_dataset_mean_ms": 1e3 * float(lp.solve_time.mean()),
                }
            )
            mcf.append(mcf_gap(problem, sset, lp))
    pd.concat(frames).to_csv(out / "days_baselines.csv", index=False)
    pd.concat(spikes).to_csv(out / "spikes_baselines.csv", index=False)
    pd.DataFrame(ts).to_csv(out / "timeseries_baselines.csv", index=False)
    pd.DataFrame(util_rows).to_csv(out / "util_day_baselines.csv", index=False)
    pd.DataFrame(timing).to_csv(out / "timing_lp.csv", index=False)
    pd.concat(mcf).to_csv(out / "mcf_gap.csv", index=False)
    export_problem_info(problems, out)
    print(f"Wrote baseline CSV files to {out}")


# --------------------------------------------------------------------------- agents
def cmd_agents(args: argparse.Namespace) -> None:
    from te_rl.agents.loading import load_policy

    out = out_dir(args.quick)
    runs_dir = Path(args.runs_dir)
    run_dirs = sorted(p.parent for p in runs_dir.glob("*/meta.json"))
    if not run_dirs:
        sys.exit(f"No runs found in {runs_dir}")
    cache: dict[tuple[str, str], tuple[TEProblem, ScenarioSet, LPSolutions]] = {}
    frames, spikes, ts, splits_rows, util_rows, timing = [], [], [], [], [], []
    for run_dir in run_dirs:
        meta = json.loads((run_dir / "meta.json").read_text())
        cfg = meta["config"]
        topo = cfg["topo"]
        policy = load_policy(run_dir)
        for problem, sset in scenario_sets(topo, args.quick):
            key = (topo, sset.split)
            if key not in cache:
                cache[key] = (problem, sset, compute_lp(problem, sset, args.jobs))
            problem, sset, lp = cache[key]
            info = {
                "run": run_dir.name,
                "experiment": cfg.get("experiment", ""),
                "variant": cfg.get("variant", "main"),
                "algo": cfg["algo"],
                "form": cfg["env"]["action_form"],
                "seed": meta["seed"],
            }
            modes = [("det", True, False), ("stoch", False, False)]
            if cfg["env"]["action_form"] == "weights":
                modes.append(("det-strict", True, True))
            if sset.split != "test" or info["variant"] != "main":
                modes = modes[:1]
            for mode, deterministic, strict in modes:
                act = policy.act_fn(deterministic=deterministic, seed=meta["seed"])
                f, s, hist = evaluate_agent(
                    problem,
                    sset,
                    lp,
                    policy.env_cfg,
                    act,
                    method=policy.label,
                    extra={**info, "eval_mode": mode},
                    strict=strict,
                )
                frames.append(f)
                spikes.append(s)
                if sset.split == "test" and mode == "det" and info["seed"] == 0:
                    _export_agent_day(
                        problem, sset, policy.label, info, hist, ts, splits_rows, util_rows
                    )
            if sset.split == "test" and info["variant"] == "main":
                timing.append({**info, "topo": topo, **policy.inference_timing(sset)})
        print(f"evaluated {run_dir.name}", flush=True)
    if splits_rows:
        _export_lp_splits(cache, splits_rows)
    pd.concat(frames).to_csv(out / f"days_agents_{runs_dir.name}.csv", index=False)
    pd.concat(spikes).to_csv(out / f"spikes_agents_{runs_dir.name}.csv", index=False)
    if ts:
        pd.DataFrame(ts).to_csv(out / f"timeseries_agents_{runs_dir.name}.csv", index=False)
        pd.DataFrame(splits_rows).to_csv(out / f"splits_agents_{runs_dir.name}.csv", index=False)
        pd.DataFrame(util_rows).to_csv(out / f"util_day_agents_{runs_dir.name}.csv", index=False)
    if timing:
        pd.DataFrame(timing).to_csv(out / f"timing_agents_{runs_dir.name}.csv", index=False)
    print(f"Wrote agent CSV files to {out}")


def _export_agent_day(problem, sset, label, info, hist, ts, splits_rows, util_rows) -> None:
    d = representative_day(sset)
    for t in range(problem.steps):
        ts.append(
            {
                "topo": problem.name,
                "day": d,
                "step": t,
                "method": label,
                "mlu": hist["mlu"][d, t],
                **info,
            }
        )
    # split ratios of the pairs hit by the first spike of the representative day
    ev = sset.events[d][0]
    for od in ev.pairs:
        p = int(np.flatnonzero(problem.core.active_idx == od)[0])
        for t in range(problem.steps):
            for k in range(problem.core.k):
                if problem.core.mask[p, k]:
                    splits_rows.append(
                        {
                            "topo": problem.name,
                            "method": label,
                            **info,
                            "pair": "->".join(problem.paths.od_pairs[od]),
                            "step": t,
                            "path": k,
                            "split": hist["splits"][d, t, p, k],
                        }
                    )
    if info["form"] == "paths" and info["algo"] == "ac":
        for t in range(problem.steps):
            for e in range(problem.core.n_arcs):
                util_rows.append(
                    {
                        "topo": problem.name,
                        "method": label,
                        "step": t,
                        "arc": e,
                        "util": hist["util"][d, t, e],
                    }
                )


def _export_lp_splits(cache, splits_rows) -> None:
    """LP-oracle split ratios of the spike pairs of the representative day (reference)."""
    for (_, split), (problem, sset, lp) in cache.items():
        if split != "test":
            continue
        d = representative_day(sset)
        for od in sset.events[d][0].pairs:
            p = int(np.flatnonzero(problem.core.active_idx == od)[0])
            for t in range(problem.steps):
                for k in np.flatnonzero(problem.core.mask[p]):
                    splits_rows.append(
                        {
                            "topo": problem.name,
                            "method": "LP-oracle",
                            "pair": "->".join(problem.paths.od_pairs[od]),
                            "step": t,
                            "path": int(k),
                            "split": lp.oracle_splits[d, t, p, k],
                        }
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("baselines", "agents"):
        p = sub.add_parser(name)
        p.add_argument("--topos", nargs="+", default=list(TOPOLOGIES))
        p.add_argument("--quick", action="store_true")
        p.add_argument("--jobs", type=int, default=None)
        if name == "agents":
            p.add_argument("--runs-dir", default=str(RUNS_DIR / "main"))
    args = parser.parse_args()
    {"baselines": cmd_baselines, "agents": cmd_agents}[args.cmd](args)


if __name__ == "__main__":
    main()
