"""Robustness test: failure of one physical link at evaluation time.

Data-plane behaviour after the failure: candidate paths crossing the failed link are
removed and each pair's traffic is renormalised over its surviving paths (fast reroute).
Uncontrolled traffic follows the InvCap OSPF route recomputed without the link.

* Static baselines (SP, ECMP-K, OSPF-InvCap, LP-static) keep their pre-failure splits,
  renormalised over surviving paths (if all their traffic used dead paths, it is spread
  equally over the survivors).
* Agents are *not* retrained: the masked softmax/softmin of their action mapping ignores
  dead paths. They see the failure only through the link utilisations in their state.
* The LP oracle and LP(t-1) are re-solved on the failed network.
"""

from __future__ import annotations

import dataclasses

import networkx as nx
import numpy as np

from te_rl import baselines
from te_rl.evaluate import LPSolutions, route
from te_rl.paths import invcap_incidence
from te_rl.problem import TECore, TEProblem
from te_rl.traffic import ScenarioSet, day_rows

SELECTION_LOAD = 0.7


def renormalize(splits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Restrict split ratios to ``mask`` and renormalise (equal split if nothing survives)."""
    x = splits * mask
    total = x.sum(-1, keepdims=True)
    equal = mask / mask.sum(-1, keepdims=True)
    return np.where(total > 1e-12, x / np.maximum(total, 1e-12), equal)


def failure_problem(problem: TEProblem, link_id: int) -> TEProblem:
    """Copy of ``problem`` in which physical link ``link_id`` (both arcs) is down."""
    topo, paths = problem.topo, problem.paths
    dead = np.flatnonzero(topo.link_of_arc == link_id)
    uses_dead = paths.incidence[:, :, dead].sum(-1) > 0
    mask = paths.mask & ~uses_dead
    if not mask[problem.core.active_idx].any(-1).all():
        raise ValueError(f"Failing link {link_id} disconnects a controlled pair")
    new_paths = dataclasses.replace(paths, mask=mask, incidence=paths.incidence * mask[..., None])
    graph = topo.graph.copy()
    graph.remove_edges_from([topo.arcs[a] for a in dead])
    if not nx.is_strongly_connected(graph):
        raise ValueError(f"Failing link {link_id} disconnects the network")
    bg_inc = invcap_incidence(dataclasses.replace(topo, graph=graph), paths.od_pairs)
    core = TECore(topo, new_paths, problem.core.active_idx, bg_inc)
    return dataclasses.replace(problem, paths=new_paths, core=core)


def choose_failed_link(problem: TEProblem, sset: ScenarioSet) -> int:
    """Deterministic rule: the most utilised link under ECMP-K at load 0.7 (test days)
    among links whose failure keeps the network and every controlled pair connected."""
    days = np.isclose(sset.load, SELECTION_LOAD)
    util = route(problem, day_rows(sset.demand[days]), problem.core.ecmp_k_splits())["util"]
    arc_util = util.mean(axis=(0, 1))
    link_util = np.array(
        [arc_util[problem.topo.link_of_arc == link].max() for link in range(problem.topo.n_links)]
    )
    for link in np.argsort(-link_util):
        try:
            failure_problem(problem, int(link))
        except ValueError:
            continue
        return int(link)
    raise RuntimeError("No link can fail without disconnecting a pair")


def failure_lp(problem: TEProblem, sset: ScenarioSet) -> LPSolutions:
    """Per-step LP on the failed network (rows 0..T of every day), sequential."""
    lp = baselines.PathLP(problem.core)
    splits, mlu = [], []
    for day in sset.demand:
        s, m = lp.solve_rows(day[:-1])
        splits.append(s)
        mlu.append(m)
    return LPSolutions(np.stack(splits), np.stack(mlu), np.zeros((sset.n_days, problem.steps + 1)))
