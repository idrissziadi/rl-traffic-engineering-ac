"""Aggregate run metadata and learning curves of an experiment into ``results/csv``.

Usage:
    python scripts/collect_runs.py main [--quick]
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from te_rl.agents.loading import method_label
from te_rl.utils import RESULTS_DIR, RUNS_DIR


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    runs_dir = RUNS_DIR / ("quick" if args.quick else "") / args.experiment
    out = RESULTS_DIR / ("quick" if args.quick else "") / "csv"
    out.mkdir(parents=True, exist_ok=True)
    rows, curves, hparams = [], [], {}
    for meta_path in sorted(runs_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        cfg = meta["config"]
        info = {
            "run": meta_path.parent.name,
            "experiment": args.experiment,
            "method": method_label(cfg),
            "algo": cfg["algo"],
            "topo": cfg["topo"],
            "form": cfg["env"]["action_form"],
            "variant": cfg.get("variant", "main"),
            "seed": meta["seed"],
        }
        summary = meta.get("summary", {})
        rows.append(
            {
                **info,
                **summary,
                "git_commit": meta["git_commit"],
                "total_steps": cfg["agent"]["total_steps"],
            }
        )
        key = (info["method"], cfg["topo"])
        if info["seed"] == 0 or key not in hparams:
            hparams[key] = {
                "Méthode": info["method"],
                "Topologie": cfg["topo"],
                **{k: str(v) for k, v in cfg["agent"].items()},
            }
        curve = pd.read_csv(meta_path.parent / "learning_curve.csv")
        for k, v in info.items():
            curve[k] = v
        curves.append(curve)
    if not rows:
        raise SystemExit(f"No runs in {runs_dir}")
    pd.DataFrame(rows).to_csv(out / f"runs_{args.experiment}.csv", index=False)
    pd.concat(curves).to_csv(out / f"learning_curves_{args.experiment}.csv", index=False)
    hp = pd.DataFrame(list(hparams.values()))
    hp = hp.drop_duplicates(subset=[c for c in hp.columns if c != "Topologie"])
    hp.drop(columns="Topologie").T.reset_index().to_csv(
        out / f"hyperparams_{args.experiment}.csv", index=False, header=False
    )
    print(f"collected {len(rows)} runs of '{args.experiment}' into {out}")


if __name__ == "__main__":
    main()
