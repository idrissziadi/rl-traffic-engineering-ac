"""Candidate paths per origin-destination pair and path-to-arc incidence matrices."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import networkx as nx
import numpy as np

from te_rl.topology import Topology

Path = tuple[str, ...]


def path_arcs(path: Path) -> list[tuple[str, str]]:
    """Return the arcs (u, v) traversed by a node path."""
    return list(zip(path[:-1], path[1:], strict=False))


def select_k_paths(
    graph: nx.DiGraph, src: str, dst: str, k: int, max_stretch: int, n_candidates: int
) -> list[Path]:
    """Select up to ``k`` simple paths, preferring arc-disjoint ones.

    The first path is the min-hop path (first one returned by ``shortest_simple_paths``,
    i.e. the deterministic shortest-path route). Each following path greedily minimises
    ``(number of arcs shared with already selected paths, hop count)`` among candidates
    whose hop count is at most ``min_hops + max_stretch``.

    Returns fewer than ``k`` paths when not enough candidates exist (handled by a mask).
    """
    candidates = [tuple(p) for p in islice(nx.shortest_simple_paths(graph, src, dst), n_candidates)]
    min_hops = len(candidates[0]) - 1
    candidates = [p for p in candidates if len(p) - 1 <= min_hops + max_stretch]
    selected: list[Path] = [candidates[0]]
    used: set[tuple[str, str]] = set(path_arcs(candidates[0]))
    remaining = candidates[1:]
    while len(selected) < k and remaining:
        best = min(
            remaining,
            key=lambda p: (sum(a in used for a in path_arcs(p)), len(p), remaining.index(p)),
        )
        selected.append(best)
        used.update(path_arcs(best))
        remaining.remove(best)
    return selected


@dataclass(frozen=True)
class PathSet:
    """Paths of all OD pairs, with incidence tensors.

    Attributes:
        od_pairs: every ordered pair (s, d), s != d, in a fixed order (index = OD id).
        paths: candidate paths of every OD pair (list of up to K node paths).
        k: number of path slots per pair (K).
        incidence: ``(n_od, K, n_arcs)`` 0/1 tensor; padded slots are all zeros.
        mask: ``(n_od, K)`` boolean, True where the path slot exists.
        hops: ``(n_od, K)`` hop count of each path (0 for padded slots).
    """

    od_pairs: tuple[tuple[str, str], ...]
    paths: tuple[tuple[Path, ...], ...]
    k: int
    incidence: np.ndarray
    mask: np.ndarray
    hops: np.ndarray

    @property
    def n_od(self) -> int:
        return len(self.od_pairs)

    @property
    def sp_incidence(self) -> np.ndarray:
        """``(n_od, n_arcs)`` incidence of the min-hop (shortest) path of each pair."""
        return self.incidence[:, 0, :]


def build_path_set(topo: Topology, k: int, max_stretch: int, n_candidates: int) -> PathSet:
    """Compute candidate paths for all OD pairs of ``topo``."""
    arc_idx = topo.arc_index()
    od_pairs = tuple((s, d) for s in topo.nodes for d in topo.nodes if s != d)
    incidence = np.zeros((len(od_pairs), k, topo.n_arcs), dtype=np.float64)
    mask = np.zeros((len(od_pairs), k), dtype=bool)
    hops = np.zeros((len(od_pairs), k), dtype=np.int64)
    all_paths = []
    for i, (s, d) in enumerate(od_pairs):
        sel = select_k_paths(topo.graph, s, d, k, max_stretch, n_candidates)
        all_paths.append(tuple(sel))
        for j, p in enumerate(sel):
            mask[i, j] = True
            hops[i, j] = len(p) - 1
            for arc in path_arcs(p):
                incidence[i, j, arc_idx[arc]] = 1.0
    return PathSet(
        od_pairs=od_pairs,
        paths=tuple(all_paths),
        k=k,
        incidence=incidence,
        mask=mask,
        hops=hops,
    )


def invcap_incidence(topo: Topology, od_pairs: tuple[tuple[str, str], ...]) -> np.ndarray:
    """``(n_od, n_arcs)`` incidence of the OSPF route with InvCap weights (``w_e = 1/c_e``).

    InvCap is the default IGP weight setting of common routers (cost = reference
    bandwidth / link bandwidth). Traffic that is not controlled by the TE agent follows it.
    """
    arc_idx = topo.arc_index()
    inc = np.zeros((len(od_pairs), topo.n_arcs))

    def weight(u: str, v: str, attr: dict) -> float:
        return 1.0 / attr["capacity"]

    for i, (s, d) in enumerate(od_pairs):
        p = nx.shortest_path(topo.graph, s, d, weight=weight)
        inc[i, [arc_idx[a] for a in path_arcs(tuple(p))]] = 1.0
    return inc
