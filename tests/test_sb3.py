"""Stable-Baselines3 runner and policy loading (smoke tests)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from te_rl.agents.loading import load_policy
from te_rl.problem import get_scenarios
from te_rl.utils import run_metadata, save_json

pytest.importorskip("stable_baselines3")


@pytest.mark.parametrize("algo", ["sac", "td3", "ac"])
def test_train_save_and_reload(toy6, tmp_path, algo) -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train import build_config, train

    overrides = ["agent.eval_freq=200"]
    if algo != "ac":
        overrides += ["agent.learning_starts=100", "agent.batch_size=32"]
    cfg = build_config(algo, "toy6", "paths", "main", "test", overrides, steps=400)
    run_dir = train(cfg, seed=0, runs_dir=tmp_path, quick=True)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["summary"]["env_steps"] >= 400
    policy = load_policy(run_dir)
    val = get_scenarios(toy6, "val", 1)
    obs = np.zeros((3, toy6.core.n_pairs + toy6.core.n_arcs + 2), dtype=np.float32)
    a = policy.act_fn(deterministic=True)(obs)
    assert a.shape == (3, toy6.core.n_pairs * toy6.core.k)
    assert np.all(np.abs(a) <= 1.0)
    timing = policy.inference_timing(val)
    assert timing["infer_median_ms"] > 0


def test_run_metadata_has_reproducibility_fields(tmp_path) -> None:
    meta = run_metadata({"a": 1}, seed=3)
    for key in ("seed", "git_commit", "versions", "config", "timestamp"):
        assert key in meta
    save_json(meta, tmp_path / "m.json")
    assert json.loads((tmp_path / "m.json").read_text())["seed"] == 3
