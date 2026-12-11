"""Network topologies: directed graphs with per-direction link capacities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class Topology:
    """A directed network.

    Attributes:
        name: topology identifier.
        graph: directed graph; each arc has a ``capacity`` and an ``arc_id`` attribute.
        nodes: node names, in configuration order.
        arcs: list of (u, v) arcs indexed by ``arc_id``.
        capacity: capacity of each arc, shape ``(n_arcs,)``.
        link_of_arc: physical (bidirectional) link index of each arc, shape ``(n_arcs,)``.
    """

    name: str
    graph: nx.DiGraph
    nodes: tuple[str, ...]
    arcs: tuple[tuple[str, str], ...]
    capacity: np.ndarray
    link_of_arc: np.ndarray

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_arcs(self) -> int:
        return len(self.arcs)

    @property
    def n_links(self) -> int:
        return int(self.link_of_arc.max()) + 1

    def arc_index(self) -> dict[tuple[str, str], int]:
        return {arc: i for i, arc in enumerate(self.arcs)}


def build_topology(cfg: dict[str, Any]) -> Topology:
    """Build a :class:`Topology` from a topology YAML config.

    Every configured link ``[u, v, c]`` becomes two arcs (u->v and v->u) of capacity ``c``.

    Raises:
        ValueError: if the graph is not strongly connected or a capacity is not positive.
    """
    graph = nx.DiGraph()
    nodes = tuple(str(n) for n in cfg["nodes"])
    graph.add_nodes_from(nodes)
    arcs: list[tuple[str, str]] = []
    caps: list[float] = []
    links: list[int] = []
    for link_id, (u, v, cap) in enumerate(cfg["links"]):
        if cap <= 0:
            raise ValueError(f"Capacity of link {u}-{v} must be positive")
        for a, b in ((u, v), (v, u)):
            graph.add_edge(a, b, capacity=float(cap), arc_id=len(arcs))
            arcs.append((a, b))
            caps.append(float(cap))
            links.append(link_id)
    if not nx.is_strongly_connected(graph):
        raise ValueError(f"Topology {cfg['name']} is not strongly connected")
    return Topology(
        name=str(cfg["name"]),
        graph=graph,
        nodes=nodes,
        arcs=tuple(arcs),
        capacity=np.asarray(caps, dtype=np.float64),
        link_of_arc=np.asarray(links, dtype=np.int64),
    )
