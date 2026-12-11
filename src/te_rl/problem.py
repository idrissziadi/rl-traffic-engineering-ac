"""TE problem definition: topology + paths + traffic, load computation and action mapping.

Everything here is pure, vectorised NumPy that works on arbitrary leading batch dimensions,
so the same code serves the Gymnasium environment, the batched training environment,
the baselines and the metrics.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from te_rl.paths import PathSet, build_path_set, invcap_incidence
from te_rl.topology import Topology, build_topology
from te_rl.traffic import (
    ScenarioSet,
    TrafficGenerator,
    build_scenario_set,
    calibrate_unit_mlu,
    gravity_od,
    node_masses,
)
from te_rl.utils import DATA_DIR, load_topology_config, load_traffic_config


def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis, restricted to ``mask``.

    Masked-out entries get exactly zero probability. Each row must have at least one
    valid entry (guaranteed: every pair has at least its shortest path).
    """
    z = np.where(mask, logits, -np.inf)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.where(mask, np.exp(z), 0.0)
    return e / e.sum(axis=-1, keepdims=True)


class TECore:
    """Link loads as a sum of flows: ``load = A^T (d * x) + background``.

    Background (non-controlled) pairs follow a fixed route given by ``bg_incidence``
    (``(n_od, E)``, rows of controlled pairs are ignored).
    """

    def __init__(
        self, topo: Topology, paths: PathSet, active_idx: np.ndarray, bg_incidence: np.ndarray
    ) -> None:
        self.capacity = topo.capacity
        self.active_idx = np.asarray(active_idx, dtype=np.int64)
        all_idx = np.arange(paths.n_od)
        self.bg_idx = np.setdiff1d(all_idx, self.active_idx)
        self.incidence = paths.incidence[self.active_idx]  # (P, K, E)
        self.mask = paths.mask[self.active_idx]  # (P, K)
        self.hops = paths.hops[self.active_idx]  # (P, K)
        self.n_pairs, self.k, self.n_arcs = self.incidence.shape
        self.n_od = paths.n_od
        self._inc_flat = self.incidence.reshape(self.n_pairs * self.k, self.n_arcs)
        self._bg_inc = bg_incidence[self.bg_idx]  # (B, E)

    def background_load(self, demand: np.ndarray) -> np.ndarray:
        """Load of non-controlled pairs (routed on their shortest path), ``(..., E)``."""
        return demand[..., self.bg_idx] @ self._bg_inc

    def loads(self, demand: np.ndarray, splits: np.ndarray) -> np.ndarray:
        """Arc loads ``(..., E)`` for demand ``(..., n_od)`` and splits ``(..., P, K)``."""
        flow = demand[..., self.active_idx, None] * splits
        flat = flow.reshape(*flow.shape[:-2], self.n_pairs * self.k)
        return flat @ self._inc_flat + self.background_load(demand)

    def utilization(self, demand: np.ndarray, splits: np.ndarray) -> np.ndarray:
        """Arc utilisation ``load / capacity``, ``(..., E)``."""
        return self.loads(demand, splits) / self.capacity

    def mlu(self, demand: np.ndarray, splits: np.ndarray) -> np.ndarray:
        """Maximum link utilisation, ``(...)``."""
        return self.utilization(demand, splits).max(axis=-1)

    def ecmp_k_splits(self) -> np.ndarray:
        """Equal split over the K candidate paths, ``(P, K)``."""
        return self.mask / self.mask.sum(axis=-1, keepdims=True)


class ActionMapper:
    """Maps a real action vector in ``[-1, 1]^dim`` to valid split ratios ``(..., P, K)``.

    * ``paths`` (form A): one logit per (pair, path); ``splits = masked_softmax(tau * a)``.
      Softmax is invariant to adding a constant per pair: one direction per pair is
      redundant, which we accept to keep the plain formulation of the subject.
    * ``weights`` (form B): one weight per arc, ``w = exp(beta * a)``; a path costs the sum
      of its arc weights and ``splits = masked_softmax(-cost / temperature)`` (softmin).
      With ``strict=True`` traffic is split equally among the minimum-cost paths
      (OSPF/ECMP semantics; piecewise constant, so only used for evaluation).
    """

    def __init__(self, core: TECore, form: str, cfg: dict[str, Any]) -> None:
        if form not in ("paths", "weights"):
            raise ValueError(f"Unknown action form {form!r}")
        self.core = core
        self.form = form
        self.tau = float(cfg["tau"])
        self.beta = float(cfg["weights_beta"])
        self.temperature = float(cfg["weights_temperature"])
        self.tie_tol = float(cfg.get("strict_tie_tol", 1e-9))

    @property
    def dim(self) -> int:
        if self.form == "paths":
            return self.core.n_pairs * self.core.k
        return self.core.n_arcs

    def path_costs(self, action: np.ndarray) -> np.ndarray:
        """Cost of every candidate path for link-weight actions, ``(..., P, K)``."""
        w = np.exp(self.beta * np.clip(action, -1.0, 1.0))
        return np.einsum("...e,pke->...pk", w, self.core.incidence)

    def to_splits(self, action: np.ndarray, strict: bool = False) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        mask = self.core.mask
        if self.form == "paths":
            logits = self.tau * a.reshape(*a.shape[:-1], self.core.n_pairs, self.core.k)
            return masked_softmax(logits, mask)
        cost = self.path_costs(a)
        if strict:
            c = np.where(mask, cost, np.inf)
            best = c.min(axis=-1, keepdims=True)
            tie = mask & (c <= best * (1.0 + self.tie_tol))
            return tie / tie.sum(axis=-1, keepdims=True)
        return masked_softmax(-cost / self.temperature, mask)


@dataclass
class TEProblem:
    """Everything that defines one TE instance (one topology, nominal or OOD traffic)."""

    name: str
    topo: Topology
    paths: PathSet
    core: TECore
    base_od: np.ndarray
    generator: TrafficGenerator
    unit_mlu: float
    demand_norm: np.ndarray
    traffic_cfg: dict[str, Any]
    topo_cfg: dict[str, Any]
    ood: bool = False

    @property
    def steps(self) -> int:
        return int(self.traffic_cfg["steps_per_day"])

    def scale_for_load(self, load: float | np.ndarray) -> float | np.ndarray:
        """Demand scale whose mean ECMP-K MLU equals ``load`` on (spike-free) training days."""
        return load / self.unit_mlu

    def active_share(self) -> float:
        """Fraction of the nominal traffic volume carried by TE-controlled pairs."""
        return float(self.base_od[self.core.active_idx].sum())

    def sample_train_day(
        self, rng: np.random.Generator, load_range: tuple[float, float], spike_prob: float
    ) -> tuple[np.ndarray, float]:
        """Sample a training day with a random load level and spike regime."""
        load = float(rng.uniform(*load_range))
        spikes = bool(rng.random() < spike_prob)
        demand, _ = self.generator.generate_day(rng, self.scale_for_load(load), spikes)
        return demand, load


def make_problem(topo_name: str, ood: bool = False) -> TEProblem:
    """Build a TE problem from ``configs/topologies/<topo_name>.yaml``.

    The controlled pairs, the demand normalisation and the load calibration always come
    from the *nominal* traffic matrix, even for the OOD variant (the agent's interface and
    the operator's notion of "load level" do not change when traffic drifts).
    """
    tcfg = load_topology_config(topo_name)
    traffic_cfg = load_traffic_config()
    topo = build_topology(tcfg)
    pcfg = tcfg["paths"]
    paths = build_path_set(topo, pcfg["k"], pcfg["max_stretch"], pcfg["n_candidates"])
    gcfg = tcfg["gravity"]
    nominal_od = gravity_od(topo.nodes, paths.od_pairs, node_masses(topo.nodes, gcfg))
    n_active = int(tcfg["active_pairs"])
    active_idx = np.sort(np.argsort(-nominal_od, kind="stable")[:n_active])
    bg_mode = tcfg.get("background_routing", "invcap")
    if bg_mode == "invcap":
        bg_inc = invcap_incidence(topo, paths.od_pairs)
    elif bg_mode == "min_hop":
        bg_inc = paths.sp_incidence
    else:
        raise ValueError(f"Unknown background_routing {bg_mode!r}")
    core = TECore(topo, paths, active_idx, bg_inc)

    nominal_gen = TrafficGenerator(nominal_od, active_idx, traffic_cfg, ood=False)
    ecmp = core.ecmp_k_splits()
    unit_mlu = calibrate_unit_mlu(
        nominal_gen,
        lambda d: core.mlu(d, ecmp),
        n_days=int(traffic_cfg["calibration_days"]),
        seed=int(traffic_cfg["seeds"]["calibration"]),
    )
    demand_norm = nominal_od[active_idx] / unit_mlu

    base_od, gen = nominal_od, nominal_gen
    if ood:
        base_od = gravity_od(topo.nodes, paths.od_pairs, node_masses(topo.nodes, gcfg, ood=True))
        gen = TrafficGenerator(base_od, active_idx, traffic_cfg, ood=True)
    return TEProblem(
        name=topo_name,
        topo=topo,
        paths=paths,
        core=core,
        base_od=base_od,
        generator=gen,
        unit_mlu=unit_mlu,
        demand_norm=demand_norm,
        traffic_cfg=traffic_cfg,
        topo_cfg=tcfg,
        ood=ood,
    )


def get_scenarios(problem: TEProblem, split: str, n_days: int | None = None) -> ScenarioSet:
    """Frozen evaluation scenarios of a split (``val``, ``test`` or ``ood``), cached on disk.

    ``n_days`` (per cell) overrides the configured number, e.g. for the quick mode.
    """
    cfg = problem.traffic_cfg
    if split == "ood" and not problem.ood:
        raise ValueError("The 'ood' split requires a problem built with ood=True")
    loads = cfg["ood_loads"] if split == "ood" else cfg["loads"]
    days = int(n_days if n_days is not None else cfg["eval_days"][split])
    key = hashlib.sha1(
        json.dumps([cfg, problem.topo_cfg], sort_keys=True).encode("utf-8")
    ).hexdigest()[:10]
    path = DATA_DIR / "scenarios" / f"{problem.name}_{split}_{days}_{key}.npz"
    if path.exists():
        return ScenarioSet.from_file(path)
    sset = build_scenario_set(
        problem.generator,
        problem.unit_mlu,
        loads,
        days,
        seed_base=int(cfg["seeds"][split]),
        tag=problem.name,
        split=split,
    )
    sset.save(path)
    return sset
