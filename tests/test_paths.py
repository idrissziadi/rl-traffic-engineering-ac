"""Topology and candidate paths."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from te_rl.paths import path_arcs, select_k_paths
from te_rl.topology import build_topology
from te_rl.utils import load_topology_config


@pytest.mark.parametrize("name", ["toy6", "abilene10"])
def test_topology_sizes_and_connectivity(name: str) -> None:
    topo = build_topology(load_topology_config(name))
    assert 6 <= topo.n_nodes <= 10
    assert nx.is_strongly_connected(topo.graph)
    assert topo.n_arcs == 2 * topo.n_links
    assert np.all(topo.capacity > 0)
    assert len(np.unique(topo.capacity)) > 1, "capacities must be heterogeneous"


def test_unconnected_topology_rejected() -> None:
    cfg = {"name": "bad", "nodes": ["A", "B", "C"], "links": [["A", "B", 1]]}
    with pytest.raises(ValueError):
        build_topology(cfg)


def test_first_path_is_min_hop(toy6) -> None:
    g = toy6.topo.graph
    for i, (s, d) in enumerate(toy6.paths.od_pairs):
        assert toy6.paths.hops[i, 0] == nx.shortest_path_length(g, s, d)


def test_incidence_matches_paths(toy6) -> None:
    arc_idx = toy6.topo.arc_index()
    for i, paths in enumerate(toy6.paths.paths):
        for j, p in enumerate(paths):
            expected = np.zeros(toy6.topo.n_arcs)
            expected[[arc_idx[a] for a in path_arcs(p)]] = 1.0
            np.testing.assert_array_equal(toy6.paths.incidence[i, j], expected)
        # padded slots are empty and masked
        for j in range(len(paths), toy6.paths.k):
            assert not toy6.paths.mask[i, j]
            assert toy6.paths.incidence[i, j].sum() == 0


def test_paths_prefer_arc_disjoint() -> None:
    # Square A-B-C-D-A plus diagonal A-C: from A to C, the two 2-hop routes are disjoint.
    g = nx.DiGraph()
    for u, v in [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A"), ("A", "C")]:
        g.add_edge(u, v)
        g.add_edge(v, u)
    paths = select_k_paths(g, "A", "C", k=3, max_stretch=2, n_candidates=10)
    assert paths[0] == ("A", "C")
    assert set(paths[1:]) == {("A", "B", "C"), ("A", "D", "C")}


def test_fewer_paths_than_k_is_masked() -> None:
    g = nx.DiGraph([("A", "B"), ("B", "A")])
    paths = select_k_paths(g, "A", "B", k=3, max_stretch=2, n_candidates=10)
    assert paths == [("A", "B")]


def test_shortest_path_crosses_low_capacity_link(toy6, abilene10) -> None:
    """Design check: min-hop routing must use weak links, otherwise SP is trivially optimal."""
    for pb in (toy6, abilene10):
        sp_arcs = pb.paths.sp_incidence[pb.core.active_idx].max(axis=0) > 0
        assert pb.topo.capacity[sp_arcs].min() < pb.topo.capacity.max()
