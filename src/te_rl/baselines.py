"""Non-learning reference routings.

* ``sp``        all traffic of a pair on its min-hop path;
* ``ecmp_k``    equal split over the K candidate paths (the subject's "equal split");
* ``ecmp_min``  equal split over the candidate paths of minimal hop count (real ECMP);
* ``invcap``    all traffic on the candidate path of minimal InvCap cost (sum of 1/c_e),
                i.e. default OSPF routing restricted to the candidate paths;
* ``lp``        per-step optimum over the candidate paths, solved on the *current*
                demand (clairvoyant oracle: a lower bound for every causal method);
* ``lp_lag``    the same LP solved on the *previous* step's demand and applied now
                (what an operator can actually deploy);
* ``lp_static`` one LP on the nominal mean traffic matrix, frozen all day;
* ``greedy``    local search that repeatedly moves traffic away from the most utilised
                link, warm-started from the previous step, on the previous demand;
* ``mcf``       arc-based multi-commodity flow over *all* paths (diagnostic only):
                measures what is lost by restricting routing to K candidate paths.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from te_rl.problem import TECore

LP_STAGE2_SLACK = 1e-6  # relative slack on the optimal MLU in the tie-breaking stage
GREEDY_STEP = 0.05  # fraction of a pair's traffic moved per greedy iteration
GREEDY_MAX_ITERS = 200


def sp_splits(core: TECore) -> np.ndarray:
    """All traffic on the first (min-hop) candidate path, ``(P, K)``."""
    x = np.zeros(core.mask.shape)
    x[:, 0] = 1.0
    return x


def ecmp_k_splits(core: TECore) -> np.ndarray:
    """Equal split over every candidate path, ``(P, K)``."""
    return core.ecmp_k_splits()


def ecmp_min_splits(core: TECore) -> np.ndarray:
    """Equal split over the candidate paths of minimal hop count, ``(P, K)``."""
    hops = np.where(core.mask, core.hops, np.iinfo(np.int64).max)
    best = hops == hops.min(axis=-1, keepdims=True)
    return best / best.sum(axis=-1, keepdims=True)


def invcap_splits(core: TECore) -> np.ndarray:
    """All traffic on the candidate path with the smallest InvCap cost, ``(P, K)``."""
    cost = np.where(core.mask, core.incidence @ (1.0 / core.capacity), np.inf)
    x = np.zeros(core.mask.shape)
    x[np.arange(core.n_pairs), cost.argmin(axis=-1)] = 1.0
    return x


class PathLP:
    """Min-MLU linear program over the candidate paths (HiGHS).

    Stage 1: ``min theta`` s.t. ``load_e <= theta * c_e``, ``sum_k x_pk = 1``, ``x >= 0``.
    Stage 2 (tie-breaking, optional): among (near-)optimal solutions, minimise the total
    utilisation ``sum_e load_e / c_e``. The MLU-optimal set is usually not a single point
    (only the bottleneck is constrained); stage 2 returns well-defined, "lean" splits.
    """

    def __init__(self, core: TECore, two_stage: bool = True) -> None:
        self.core = core
        self.two_stage = two_stage
        self.valid = np.argwhere(core.mask)  # (n_vars, 2): (pair, path)
        n = len(self.valid)
        self.n_vars = n
        self._inc = core.incidence[self.valid[:, 0], self.valid[:, 1]]  # (n, E)
        self._a_eq = np.zeros((core.n_pairs, n + 1))
        self._a_eq[self.valid[:, 0], np.arange(n)] = 1.0
        self._bounds = [(0.0, 1.0)] * n + [(0.0, None)]
        self._path_cost = (self._inc / core.capacity).sum(axis=1)  # sum_e A_pe / c_e

    def solve(self, demand: np.ndarray) -> tuple[np.ndarray, float]:
        """Optimal splits ``(P, K)`` and MLU for one demand vector ``(n_od,)``."""
        core = self.core
        d_var = demand[core.active_idx][self.valid[:, 0]]  # (n,)
        flow_coef = (self._inc * d_var[:, None]).T  # (E, n): load_e = flow_coef @ x + bg
        bg = core.background_load(demand)
        a_ub = np.hstack([flow_coef, -core.capacity[:, None]])
        c = np.zeros(self.n_vars + 1)
        c[-1] = 1.0
        b_eq = np.ones(core.n_pairs)
        res = linprog(
            c,
            A_ub=a_ub,
            b_ub=-bg,
            A_eq=self._a_eq,
            b_eq=b_eq,
            bounds=self._bounds,
            method="highs",
        )
        if res.status != 0:
            raise RuntimeError(f"LP stage 1 failed: {res.message}")
        theta = float(res.x[-1])
        x = res.x[:-1]
        if self.two_stage:
            cap_limit = theta * (1.0 + LP_STAGE2_SLACK) * core.capacity - bg
            res2 = linprog(
                self._path_cost * d_var,
                A_ub=flow_coef,
                b_ub=cap_limit,
                A_eq=self._a_eq[:, :-1],
                b_eq=b_eq,
                bounds=self._bounds[:-1],
                method="highs",
            )
            if res2.status == 0:
                x = res2.x
        splits = np.zeros(core.mask.shape)
        splits[self.valid[:, 0], self.valid[:, 1]] = np.clip(x, 0.0, 1.0)
        splits /= splits.sum(axis=-1, keepdims=True)
        return splits, theta

    def solve_rows(self, demand_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Solve for every row of ``(R, n_od)``; returns splits ``(R, P, K)`` and MLU ``(R,)``."""
        out = [self.solve(d) for d in demand_rows]
        return np.stack([s for s, _ in out]), np.array([t for _, t in out])


def greedy_splits(
    core: TECore,
    demand: np.ndarray,
    init: np.ndarray,
    step: float = GREEDY_STEP,
    max_iters: int = GREEDY_MAX_ITERS,
) -> np.ndarray:
    """Local search: move ``step`` of a pair's traffic off the most utilised link.

    At each iteration, every move "(pair p, path k -> path k')" with k crossing the
    bottleneck and k' avoiding it is evaluated exactly; the best one is applied if it
    lowers the MLU. Stops when no move improves the MLU.
    """
    x = init.copy()
    d_act = demand[core.active_idx]
    load = core.loads(demand, x)
    inc = core.incidence  # (P, K, E)
    for _ in range(max_iters):
        util = load / core.capacity
        mlu = util.max()
        e_star = int(util.argmax())
        src = np.argwhere((inc[:, :, e_star] > 0) & (x > 1e-12))
        if len(src) == 0:
            break
        best_val, best_move = mlu, None
        for p, k in src:
            amount = min(step, x[p, k])
            for k2 in np.flatnonzero(core.mask[p] & (inc[p, :, e_star] == 0)):
                new_load = load + amount * d_act[p] * (inc[p, k2] - inc[p, k])
                val = (new_load / core.capacity).max()
                if val < best_val - 1e-12:
                    best_val, best_move = val, (p, k, k2, amount, new_load)
        if best_move is None:
            break
        p, k, k2, amount, load = best_move
        x[p, k] -= amount
        x[p, k2] += amount
    return x


def greedy_day(core: TECore, observed_rows: np.ndarray) -> np.ndarray:
    """Greedy splits for each step, computed on the observed (previous-step) demand.

    Warm-started from the previous step's solution (incremental re-optimisation).
    """
    x = core.ecmp_k_splits()
    out = []
    for d in observed_rows:
        x = greedy_splits(core, d, x)
        out.append(x)
    return np.stack(out)


def mcf_edge_lp(core: TECore, demand: np.ndarray, nodes: tuple[str, ...], arcs) -> float:
    """Minimum MLU of an arc-based multi-commodity flow (every pair, every path).

    Commodities are aggregated per source node: variables ``f[s, e] >= 0`` with flow
    conservation; all traffic (including background pairs) is routed freely. This is a
    lower bound of the path-restricted LP.
    """
    n, n_arcs = len(nodes), len(arcs)
    node_id = {v: i for i, v in enumerate(nodes)}
    od = np.zeros((n, n))
    pairs = [(s, t) for s in nodes for t in nodes if s != t]
    for i, (s, t) in enumerate(pairs):
        od[node_id[s], node_id[t]] = demand[i]
    n_var = n * n_arcs + 1
    a_eq = np.zeros((n * n, n_var))
    b_eq = np.zeros(n * n)
    for s in range(n):
        for e, (u, v) in enumerate(arcs):
            col = s * n_arcs + e
            a_eq[s * n + node_id[u], col] += 1.0  # out of u
            a_eq[s * n + node_id[v], col] -= 1.0  # into v
        for v in range(n):
            b_eq[s * n + v] = od[s].sum() if v == s else -od[s, v]
    a_ub = np.zeros((n_arcs, n_var))
    for s in range(n):
        a_ub[np.arange(n_arcs), s * n_arcs + np.arange(n_arcs)] = 1.0
    a_ub[:, -1] = -core.capacity
    c = np.zeros(n_var)
    c[-1] = 1.0
    res = linprog(c, A_ub=a_ub, b_ub=np.zeros(n_arcs), A_eq=a_eq, b_eq=b_eq, method="highs")
    if res.status != 0:
        raise RuntimeError(f"MCF LP failed: {res.message}")
    return float(res.x[-1])
