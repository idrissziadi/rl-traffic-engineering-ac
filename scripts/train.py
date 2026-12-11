"""Train one agent (one algorithm, topology, action form, seed and variant).

Examples:
    python scripts/train.py --algo ac --topo abilene10 --form paths --seed 0
    python scripts/train.py --algo sac --topo toy6 --form weights --seed 1 --steps 50000
    python scripts/train.py --algo ac --topo abilene10 --variant gamma0 --set agent.gamma=0

Each run writes ``runs/<runs-subdir>/<run_id>/``: ``meta.json`` (full config, seed, git
commit, versions, CPU/wall time), ``learning_curve.csv`` and the checkpoints.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from te_rl.env import load_env_config
from te_rl.problem import get_scenarios, make_problem
from te_rl.utils import (
    RUNS_DIR,
    CpuTimer,
    apply_overrides,
    load_agent_config,
    run_metadata,
    save_json,
    set_global_seed,
)

QUICK_VAL_DAYS = 1


def build_config(
    algo: str,
    topo: str,
    form: str,
    variant: str,
    experiment: str,
    overrides: list[str],
    steps: int | None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "algo": algo,
        "topo": topo,
        "variant": variant,
        "experiment": experiment,
        "env": load_env_config({"action_form": form}),
        "agent": load_agent_config(algo),
    }
    cfg = apply_overrides(cfg, overrides)
    if steps is not None:
        cfg["agent"]["total_steps"] = int(steps)
    return cfg


def run_id(cfg: dict[str, Any], seed: int) -> str:
    return f"{cfg['topo']}_{cfg['algo']}_{cfg['env']['action_form']}_{cfg['variant']}_s{seed}"


def train(cfg: dict[str, Any], seed: int, runs_dir: Path, quick: bool) -> Path:
    set_global_seed(seed, torch_threads=1)
    problem = make_problem(cfg["topo"])
    val = get_scenarios(problem, "val", QUICK_VAL_DAYS if quick else None)
    run_dir = runs_dir / run_id(cfg, seed)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    meta = run_metadata(cfg, seed)
    save_json(meta, run_dir / "meta.json")
    total = int(cfg["agent"]["total_steps"])
    with CpuTimer() as timer:
        if cfg["algo"] == "ac":
            from te_rl.agents.ac_gaussian import train_ac

            summary = train_ac(problem, cfg["env"], cfg["agent"], seed, run_dir, val, total)
        else:
            from te_rl.agents.sb3_runner import train_sb3

            summary = train_sb3(problem, cfg, seed, run_dir, val, total)
    meta["summary"] = {**summary, "wall_s": timer.wall, "cpu_s": timer.cpu}
    save_json(meta, run_dir / "meta.json")
    print(f"[{run_dir.name}] done in {timer.wall:.1f}s wall / {timer.cpu:.1f}s CPU: {summary}")
    return run_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--algo", choices=["ac", "sac", "td3", "ppo"], required=True)
    p.add_argument("--topo", default="abilene10")
    p.add_argument("--form", choices=["paths", "weights"], default="paths")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="override the env-step budget")
    p.add_argument("--variant", default="main", help="name of an ablation/HP variant")
    p.add_argument("--experiment", default="main")
    p.add_argument("--set", nargs="*", default=[], help="config overrides key.sub=value")
    p.add_argument("--runs-dir", default=str(RUNS_DIR / "main"))
    p.add_argument("--quick", action="store_true", help="tiny validation set")
    args = p.parse_args()
    cfg = build_config(
        args.algo, args.topo, args.form, args.variant, args.experiment, args.set, args.steps
    )
    train(cfg, args.seed, Path(args.runs_dir), args.quick)


if __name__ == "__main__":
    main()
