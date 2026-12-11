"""Traffic generation, calibration and frozen scenario sets."""

from __future__ import annotations

import numpy as np

from te_rl.traffic import ScenarioSet, build_scenario_set, day_rows, diurnal_profile


def test_day_shape_and_positivity(toy6, day) -> None:
    assert day.shape == (toy6.steps + 2, toy6.core.n_od)
    assert np.all(day > 0)


def test_profile_has_night_trough_and_peaks(toy6) -> None:
    prof = diurnal_profile(96, toy6.traffic_cfg["diurnal"])
    assert prof.max() == 1.0
    assert prof[12] < 0.5  # 3 am
    assert prof[36] > 0.7  # 9 am
    assert prof[80] > 0.7  # 8 pm


def test_generation_is_deterministic(toy6) -> None:
    a, ea = toy6.generator.generate_day(np.random.default_rng(7), 1.0, True)
    b, eb = toy6.generator.generate_day(np.random.default_rng(7), 1.0, True)
    np.testing.assert_array_equal(a, b)
    assert ea == eb


def test_spikes_multiply_demand_inside_window(toy6) -> None:
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    spiky, events = toy6.generator.generate_day(rng_a, 1.0, True)
    assert len(events) >= 1
    for ev in events:
        assert 0 <= ev.start < ev.end <= toy6.steps
        assert set(ev.pairs) <= set(toy6.core.active_idx.tolist())
    # Same rng stream without spikes differs only inside spike windows.
    calm, _ = toy6.generator.generate_day(rng_b, 1.0, False)
    ratio = spiky / calm
    touched = np.zeros_like(ratio, dtype=bool)
    for ev in events:
        touched[1 + ev.start : 1 + ev.end, list(ev.pairs)] = True
    np.testing.assert_allclose(ratio[~touched], 1.0)
    assert np.all(ratio[touched] >= 2.0 - 1e-9)


def test_load_calibration_is_linear_and_unbiased(toy6) -> None:
    """Fresh spike-free days at target load L have mean ECMP-K MLU close to L."""
    ecmp = toy6.core.ecmp_k_splits()
    rng = np.random.default_rng(12345)
    for load in (0.4, 1.1):
        mlus = [
            toy6.core.mlu(
                day_rows(toy6.generator.generate_day(rng, toy6.scale_for_load(load), False)[0]),
                ecmp,
            ).mean()
            for _ in range(40)
        ]
        assert abs(np.mean(mlus) / load - 1.0) < 0.05


def test_scenario_set_roundtrip(toy6, tmp_path) -> None:
    sset = build_scenario_set(toy6.generator, toy6.unit_mlu, [0.7], 2, 3000, "toy6", "test")
    assert sset.n_days == 4 and sset.spiky.sum() == 2
    sset.save(tmp_path / "s.npz")
    back = ScenarioSet.from_file(tmp_path / "s.npz")
    np.testing.assert_array_equal(back.demand, sset.demand)
    assert back.events == sset.events


def test_splits_use_disjoint_seeds(toy6) -> None:
    a = build_scenario_set(toy6.generator, toy6.unit_mlu, [0.7], 1, 2000, "toy6", "val")
    b = build_scenario_set(toy6.generator, toy6.unit_mlu, [0.7], 1, 3000, "toy6", "test")
    assert not np.allclose(a.demand, b.demand)
