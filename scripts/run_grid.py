"""Run a grid of training runs described by ``configs/experiments/<name>.yaml`` in parallel.

Each entry of ``entries`` expands to the Cartesian product
``algos x topos x forms x seeds x variants`` (a variant = a list of config overrides).

Usage:
    python scripts/run_grid.py main [--jobs 12] [--dry-run] [--skip-existing]
"""

from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from te_rl.utils import CONFIG_DIR, PROJECT_ROOT, load_yaml

# One thread per run for every numeric library: runs are parallelised across processes,
# and BLAS thread pools would otherwise oversubscribe the cores.
SINGLE_THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def expand(exp: dict) -> list[list[str]]:
    cmds = []
    for entry in exp["entries"]:
        variants = entry.get("variants", {"main": []})
        for algo, topo, form, seed, (variant, overrides) in itertools.product(
            entry["algos"], entry["topos"], entry["forms"], entry["seeds"], variants.items()
        ):
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "train.py"),
                "--algo",
                algo,
                "--topo",
                topo,
                "--form",
                form,
                "--seed",
                str(seed),
                "--variant",
                variant,
                "--experiment",
                exp["name"],
                "--runs-dir",
                str(PROJECT_ROOT / exp["runs_dir"]),
            ]
            if "steps" in entry:
                cmd += ["--steps", str(entry["steps"])]
            if exp.get("quick"):
                cmd.append("--quick")
            if overrides:
                cmd += ["--set", *overrides]
            cmds.append(cmd)
    return cmds


def run_dir_of(cmd: list[str]) -> Path:
    arg = dict(zip(cmd[2::2], cmd[3::2], strict=False))
    return Path(arg["--runs-dir"]) / (
        f"{arg['--topo']}_{arg['--algo']}_{arg['--form']}_{arg['--variant']}_s{arg['--seed']}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment")
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip runs whose meta.json already has a summary",
    )
    args = p.parse_args()
    exp = load_yaml(CONFIG_DIR / "experiments" / f"{args.experiment}.yaml")
    exp["name"] = args.experiment
    cmds = expand(exp)
    if args.skip_existing:
        cmds = [c for c in cmds if '"summary"' not in _read(run_dir_of(c) / "meta.json")]
    # longest runs first (SAC, then TD3, PPO, AC) for better packing
    order = {"sac": 0, "td3": 1, "ppo": 2, "ac": 3}
    cmds.sort(key=lambda c: order[c[c.index("--algo") + 1]])
    jobs = args.jobs or exp.get("jobs", 8)
    print(f"{len(cmds)} runs, {jobs} in parallel")
    if args.dry_run:
        for c in cmds:
            print(" ".join(c[2:]))
        return
    log_dir = PROJECT_ROOT / exp["runs_dir"] / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def run(cmd: list[str]) -> int:
        name = run_dir_of(cmd).name
        env = {**os.environ, **SINGLE_THREAD_ENV}
        with open(log_dir / f"{name}.log", "w", encoding="utf-8") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        print(
            f"[{time.perf_counter() - t0:7.0f}s] {'OK ' if code == 0 else 'ERR'} {name}", flush=True
        )
        return code

    with ThreadPoolExecutor(jobs) as ex:
        codes = list(ex.map(run, cmds))
    failed = sum(c != 0 for c in codes)
    print(f"done in {time.perf_counter() - t0:.0f}s, {failed} failed")
    sys.exit(1 if failed else 0)


def _read(path: Path) -> str:
    return path.read_text() if path.exists() else ""


if __name__ == "__main__":
    main()
