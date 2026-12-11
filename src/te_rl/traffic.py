"""Synthetic traffic scenarios: gravity model, diurnal profile, AR(1) noise and spikes.

Array convention: a day is stored with ``T + 2`` rows. Row 0 is the step *before* the day
starts (t = -1, needed for the "previous demand" information mode), row ``t + 1`` is
step ``t`` for ``t = 0 .. T-1`` and the last row is step ``T`` (first step of the next day),
only used to build the bootstrap observation at truncation. ``day_rows`` extracts the
``T`` steps that are actually routed and scored.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from te_rl.utils import atomic_save, derive_seed

HOURS_PER_DAY = 24.0


def day_rows(demand: np.ndarray) -> np.ndarray:
    """The ``T`` routed steps of a ``(..., T + 2, n_od)`` day array."""
    return demand[..., 1:-1, :]


def node_masses(nodes: tuple[str, ...], gcfg: dict[str, Any], ood: bool = False) -> np.ndarray:
    """Gravity masses of the nodes.

    If ``gcfg["masses"]`` is given (e.g. metro populations), it is used as the nominal mass;
    the OOD variant multiplies it by a log-normal perturbation drawn with ``ood_seed``.
    Otherwise masses are log-normal draws with ``seed`` (nominal) or ``ood_seed`` (OOD).
    """
    if "masses" in gcfg:
        base = np.array([float(gcfg["masses"][n]) for n in nodes])
        if not ood:
            return base
        rng = np.random.default_rng(gcfg["ood_seed"])
        return base * rng.lognormal(0.0, gcfg["ood_sigma"], size=len(nodes))
    rng = np.random.default_rng(gcfg["ood_seed"] if ood else gcfg["seed"])
    return rng.lognormal(mean=0.0, sigma=gcfg["sigma"], size=len(nodes))


def gravity_od(
    nodes: tuple[str, ...], od_pairs: tuple[tuple[str, str], ...], masses: np.ndarray
) -> np.ndarray:
    """Gravity-model demand share of every OD pair (sums to 1): ``d(s, t) ~ m(s) m(t)``."""
    mass = dict(zip(nodes, masses, strict=True))
    w = np.array([mass[s] * mass[d] for s, d in od_pairs], dtype=np.float64)
    return w / w.sum()


def diurnal_profile(steps: int, cfg: dict[str, Any]) -> np.ndarray:
    """Relative traffic volume of each step of the day, normalised to a maximum of 1."""
    hours = np.arange(steps) * HOURS_PER_DAY / steps
    prof = np.full(steps, cfg["night_floor"], dtype=np.float64)
    for center, width, amp in cfg["bumps"]:
        prof += amp * np.exp(-0.5 * ((hours - center) / width) ** 2)
    return prof / prof.max()


@dataclass(frozen=True)
class SpikeEvent:
    """A sudden demand surge on one or two pairs during ``[start, end)`` (step indices)."""

    start: int
    end: int
    pairs: tuple[int, ...]
    multiplier: float


class TrafficGenerator:
    """Generates one-day demand matrices for a given network."""

    def __init__(
        self,
        base_od: np.ndarray,
        spike_pairs: np.ndarray,
        cfg: dict[str, Any],
        ood: bool = False,
    ) -> None:
        """
        Args:
            base_od: gravity share of every OD pair (sums to 1).
            spike_pairs: OD indices that can be hit by spikes (the TE-controlled pairs).
            cfg: traffic configuration (``configs/traffic.yaml``).
            ood: use the out-of-distribution spike regime.
        """
        self.base_od = np.asarray(base_od, dtype=np.float64)
        self.spike_pairs = np.asarray(spike_pairs, dtype=np.int64)
        self.cfg = cfg
        self.steps = int(cfg["steps_per_day"])
        self.profile = diurnal_profile(self.steps, cfg["diurnal"])
        self.spike_cfg = cfg["ood_spikes"] if ood else cfg["spikes"]

    def profile_rows(self) -> np.ndarray:
        """Profile of the ``T + 2`` stored rows (see module docstring)."""
        return self.profile[np.arange(-1, self.steps + 1) % self.steps]

    def generate_day(
        self, rng: np.random.Generator, scale: float, spikes: bool
    ) -> tuple[np.ndarray, list[SpikeEvent]]:
        """Generate a ``(T + 2, n_od)`` demand array and its spike events."""
        n_od = self.base_od.size
        noise_cfg = self.cfg["noise"]
        sigma, rho = noise_cfg["sigma"], noise_cfg["rho"]
        innov = np.sqrt(1.0 - rho**2) * sigma
        n_rows = self.steps + 2
        z = np.empty((n_rows, n_od))
        z[0] = rng.normal(0.0, sigma, n_od)
        eps = rng.normal(0.0, 1.0, (n_rows - 1, n_od))
        for t in range(1, n_rows):
            z[t] = rho * z[t - 1] + innov * eps[t - 1]
        noise = np.exp(z - 0.5 * sigma**2)
        day_sigma = noise_cfg["day_sigma"]
        day_factor = np.exp(rng.normal(0.0, day_sigma) - 0.5 * day_sigma**2)
        demand = scale * day_factor * self.profile_rows()[:, None] * self.base_od[None, :] * noise
        events: list[SpikeEvent] = []
        if spikes:
            events = self._sample_spikes(rng)
            for ev in events:
                demand[1 + ev.start : 1 + ev.end, list(ev.pairs)] *= ev.multiplier
        return demand, events

    def _sample_spikes(self, rng: np.random.Generator) -> list[SpikeEvent]:
        sc = self.spike_cfg
        n = 1 + int(rng.poisson(sc["n_extra_mean"]))
        events = []
        for _ in range(n):
            n_pairs = 2 if rng.random() < sc["two_pairs_prob"] else 1
            pairs = tuple(int(p) for p in rng.choice(self.spike_pairs, n_pairs, replace=False))
            dur = int(rng.integers(sc["duration"][0], sc["duration"][1] + 1))
            start = int(rng.integers(0, self.steps - dur + 1))
            mult = float(rng.uniform(*sc["multiplier"]))
            events.append(SpikeEvent(start, start + dur, pairs, mult))
        return events


def calibrate_unit_mlu(
    gen: TrafficGenerator,
    mlu_fn: Callable[[np.ndarray], np.ndarray],
    n_days: int,
    seed: int,
) -> float:
    """Mean reference (ECMP-K) MLU of spike-free days generated at scale 1.

    Every load in the model is linear in the scale, so the scale giving a target mean
    ECMP-K MLU ``L`` is simply ``L / unit_mlu``. Only the calibration seed stream (disjoint
    from validation/test) is used: no information leaks from evaluation data.
    """
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_days):
        demand, _ = gen.generate_day(rng, scale=1.0, spikes=False)
        vals.append(mlu_fn(day_rows(demand)).mean())
    return float(np.mean(vals))


@dataclass
class ScenarioSet:
    """A frozen set of evaluation days, shared by every method.

    Attributes:
        demand: ``(D, T + 2, n_od)`` demand of every day (see module docstring).
        load: ``(D,)`` target load level of each day.
        spiky: ``(D,)`` whether spikes were injected.
        events: spike events of each day.
        split: name of the split (val / test / ood).
    """

    demand: np.ndarray
    load: np.ndarray
    spiky: np.ndarray
    events: list[list[SpikeEvent]] = field(default_factory=list)
    split: str = ""

    @property
    def n_days(self) -> int:
        return int(self.demand.shape[0])

    def subset(self, idx: np.ndarray) -> ScenarioSet:
        idx = np.asarray(idx)
        return ScenarioSet(
            demand=self.demand[idx],
            load=self.load[idx],
            spiky=self.spiky[idx],
            events=[self.events[i] for i in idx],
            split=self.split,
        )

    def save(self, path: str | Path) -> None:
        rows = [
            (
                d,
                ev.start,
                ev.end,
                ev.pairs[0],
                ev.pairs[1] if len(ev.pairs) > 1 else -1,
                ev.multiplier,
            )
            for d, evs in enumerate(self.events)
            for ev in evs
        ]
        ev_arr = np.array(rows, dtype=np.float64).reshape(-1, 6)
        atomic_save(
            path,
            lambda tmp: np.savez_compressed(
                tmp,
                demand=self.demand,
                load=self.load,
                spiky=self.spiky,
                events=ev_arr,
                split=np.array(self.split),
            ),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ScenarioSet:
        z = np.load(path)
        n_days = z["demand"].shape[0]
        events: list[list[SpikeEvent]] = [[] for _ in range(n_days)]
        for d, s, e, p0, p1, m in z["events"]:
            pairs = (int(p0),) if p1 < 0 else (int(p0), int(p1))
            events[int(d)].append(SpikeEvent(int(s), int(e), pairs, float(m)))
        return cls(z["demand"], z["load"], z["spiky"].astype(bool), events, str(z["split"]))


def build_scenario_set(
    gen: TrafficGenerator,
    unit_mlu: float,
    loads: list[float],
    n_days: int,
    seed_base: int,
    tag: str,
    split: str,
) -> ScenarioSet:
    """Generate ``n_days`` days for every (load, spikes) cell with dedicated seeds."""
    demands, load_arr, spiky_arr, events = [], [], [], []
    for li, load in enumerate(loads):
        for spikes in (False, True):
            for day in range(n_days):
                rng = np.random.default_rng(
                    derive_seed(seed_base, tag, split, li, int(spikes), day)
                )
                d, ev = gen.generate_day(rng, scale=load / unit_mlu, spikes=spikes)
                demands.append(d)
                load_arr.append(load)
                spiky_arr.append(spikes)
                events.append(ev)
    return ScenarioSet(
        demand=np.stack(demands),
        load=np.asarray(load_arr, dtype=np.float64),
        spiky=np.asarray(spiky_arr, dtype=bool),
        events=events,
        split=split,
    )
