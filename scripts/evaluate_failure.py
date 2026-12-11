"""Robustness to a link failure at evaluation time (no retraining).

Evaluated on the spiky test days at loads 0.7 and 0.9. The failed link is chosen by a fixed
rule (``te_rl.robustness.choose_failed_link``), never by looking at agent results.

Usage:
    python scripts/evaluate_failure.py [--runs-dir runs/main] [--quick]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from te_rl import baselines
from te_rl.agents.loading import load_policy
from te_rl.evaluate import evaluate_agent, metrics_frames, route
from te_rl.problem import get_scenarios, make_problem
from te_rl.robustness import choose_failed_link, failure_lp, failure_problem, renormalize
from te_rl.traffic import day_rows
from te_rl.utils import RESULTS_DIR, RUNS_DIR

TOPOLOGIES = ("toy6", "abilene10")
FAILURE_LOADS = (0.7, 0.9)
QUICK_DAYS = 3


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default=str(RUNS_DIR / "main"))
    p.add_argument("--topos", nargs="+", default=list(TOPOLOGIES))
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    out = RESULTS_DIR / ("quick" if args.quick else "") / "csv"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for topo in args.topos:
        problem = make_problem(topo)
        sset = get_scenarios(problem, "test", QUICK_DAYS if args.quick else None)
        link = choose_failed_link(problem, sset)
        u, v = problem.topo.arcs[int(np.flatnonzero(problem.topo.link_of_arc == link)[0])]
        days = np.flatnonzero(np.isin(np.round(sset.load, 3), FAILURE_LOADS) & sset.spiky)
        sub = sset.subset(days)
        sub.split = "failure"
        fp = failure_problem(problem, link)
        lp = failure_lp(fp, sub)
        static_lp, _ = baselines.PathLP(problem.core).solve(problem.base_od)
        mask = fp.core.mask
        statics = {
            "SP": baselines.sp_splits(problem.core),
            "ECMP-K": baselines.ecmp_k_splits(problem.core),
            "OSPF-InvCap": baselines.invcap_splits(problem.core),
            "LP-static": static_lp,
        }
        extra = {"family": "baseline", "failed_link": f"{u}-{v}"}
        rows = day_rows(sub.demand)
        for name, splits in {
            **{k: renormalize(s, mask) for k, s in statics.items()},
            "LP(t-1)": lp.lag_splits,
            "LP-oracle": lp.oracle_splits,
        }.items():
            r = route(fp, rows, splits)
            f, _ = metrics_frames(fp, sub, lp, name, splits, r["mlu"], r["overflow"], extra)
            frames.append(f)
        for meta_path in sorted(Path(args.runs_dir).glob(f"{topo}_*_main_s*/meta.json")):
            meta = json.loads(meta_path.read_text())
            policy = load_policy(meta_path.parent)
            act = policy.act_fn(deterministic=True, seed=meta["seed"])
            info = {
                "family": "agent",
                "failed_link": f"{u}-{v}",
                "algo": meta["config"]["algo"],
                "form": meta["config"]["env"]["action_form"],
                "seed": meta["seed"],
                "run": meta_path.parent.name,
                "eval_mode": "det",
            }
            f, _, _ = evaluate_agent(fp, sub, lp, policy.env_cfg, act, policy.label, info)
            frames.append(f)
        print(f"[{topo}] failed link {u}-{v}: {len(days)} days evaluated", flush=True)
    pd.concat(frames).to_csv(out / "days_failure.csv", index=False)
    print(f"Wrote {out / 'days_failure.csv'}")


if __name__ == "__main__":
    main()
