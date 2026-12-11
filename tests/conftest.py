"""Shared fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from te_rl.env import load_env_config
from te_rl.problem import TEProblem, make_problem


@pytest.fixture(scope="session")
def toy6() -> TEProblem:
    return make_problem("toy6")


@pytest.fixture(scope="session")
def abilene10() -> TEProblem:
    return make_problem("abilene10")


@pytest.fixture()
def env_cfg() -> dict:
    return load_env_config()


@pytest.fixture()
def day(toy6: TEProblem) -> np.ndarray:
    demand, _ = toy6.generator.generate_day(
        np.random.default_rng(0), toy6.scale_for_load(0.9), True
    )
    return demand
