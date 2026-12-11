"""Shared utilities: seeding, configuration loading, run metadata."""

from __future__ import annotations

import copy
import json
import os
import platform
import random
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
RUNS_DIR = PROJECT_ROOT / "runs"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def set_global_seed(seed: int, torch_threads: int | None = 1) -> None:
    """Seed python, numpy and torch, and make torch deterministic on CPU.

    Environments and scenario generators use their own ``np.random.Generator``;
    this function only covers the global states used by third-party code.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - global state used by third-party code
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch_threads is not None:
            torch.set_num_threads(torch_threads)
        torch.use_deterministic_algorithms(True)
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        pass


def derive_seed(*parts: int | str) -> int:
    """Derive a stable 31-bit seed from integers/strings (independent of PYTHONHASHSEED)."""
    seq = np.random.SeedSequence([_to_int(p) for p in parts])
    return int(seq.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


def _to_int(part: int | str) -> int:
    if isinstance(part, int):
        return part
    return int.from_bytes(str(part).encode("utf-8"), "little") % (2**63)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_update(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``other`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(cfg: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply ``a.b.c=value`` overrides (value parsed as YAML) to a config dict."""
    out = copy.deepcopy(cfg)
    for item in overrides:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def load_topology_config(name: str) -> dict[str, Any]:
    """Load ``configs/topologies/<name>.yaml``."""
    return load_yaml(CONFIG_DIR / "topologies" / f"{name}.yaml")


def load_traffic_config() -> dict[str, Any]:
    """Load ``configs/traffic.yaml``."""
    return load_yaml(CONFIG_DIR / "traffic.yaml")


def load_agent_config(algo: str) -> dict[str, Any]:
    """Load ``configs/agents/<algo>.yaml``."""
    return load_yaml(CONFIG_DIR / "agents" / f"{algo}.yaml")


def git_commit_hash() -> str:
    """Return the current git commit hash (with a ``-dirty`` suffix if needed)."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", "src", "configs", "scripts"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
        ).returncode
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_metadata(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Collect reproducibility metadata for a run."""
    import gymnasium
    import scipy
    import torch

    return {
        "seed": seed,
        "git_commit": git_commit_hash(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "versions": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "scipy": scipy.__version__,
        },
        "config": config,
    }


def save_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` as pretty JSON, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def atomic_save(path: str | Path, writer: Any) -> None:
    """Write a file atomically: ``writer(tmp_path)`` then rename (safe for parallel runs).

    Several training processes may build the same cached scenario/LP file concurrently;
    a reader must never see a partially written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    writer(tmp)
    os.replace(tmp, path)


class CsvLogger:
    """Append rows to a CSV file (header written at creation)."""

    def __init__(self, path: str | Path, header: list[str]) -> None:
        self.path = Path(path)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(",".join(header) + "\n")

    def write(self, row: list[Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(",".join(str(v) for v in row) + "\n")


class CpuTimer:
    """Measure wall-clock and process CPU time of a block."""

    def __enter__(self) -> CpuTimer:
        self._wall0 = time.perf_counter()
        self._cpu0 = time.process_time()
        return self

    def __exit__(self, *exc: object) -> None:
        self.wall = time.perf_counter() - self._wall0
        self.cpu = time.process_time() - self._cpu0
