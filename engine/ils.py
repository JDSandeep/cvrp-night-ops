"""
ils: iterated local search with ruin-and-recreate and simulated-annealing-style acceptance.
Pure Python (+ NumPy for set-up), no UI.

    solve(inst, time_limit=30.0, seed=42) -> SolveResult

Timing covers EVERYTHING after parsing: distance matrix, neighbour lists,
Clarke-Wright start, local search, perturbation loop. Monotonic clock
(time.perf_counter); the deadline is checked inside the local search too.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

from .cvrp_core import Instance, build_distance_matrix, clarke_wright, validate_solution
from .local_search import RoutingState, build_neighbours, local_search

__all__ = ["SolveSettings", "SolveResult", "solve"]


@dataclass(frozen=True)
class SolveSettings:
    time_limit: float = 30.0          # seconds, wall clock, includes all preprocessing
    seed: int = 42
    k_neighbours: int = 20            # granular neighbour list size for local search
    cw_lambda: float = 1.0            # savings parameter for the starting solution
    p_route_removal: float = 0.3      # probability a perturbation removes a whole route
    cluster_min: int = 8              # cluster ruin size range (customers)
    cluster_max: int = 30
    t_start_frac: float = 0.002       # SA temperature at start, as a fraction of the start cost
    t_end_frac: float = 0.00002       # SA temperature at the deadline
    safety_margin: float = 0.05       # stop the loop this many seconds before the limit


@dataclass
class SolveResult:
    instance_name: str
    settings: SolveSettings
    routes: list                      # original node IDs, [depot, ..., depot]
    cost: int
    vehicles: int
    elapsed_s: float                  # actual optimisation wall-clock time
    best_found_at_s: float
    convergence: list                 # [(seconds, best cost)] every time the best improves
    iterations: int
    accepted: int
    start_cost_cw: int
    cost_after_first_ls: int
    time_first_ls_s: float
    feasible: bool = False
    validation_errors: list = field(default_factory=list)


def _ruin(state: RoutingState, rng: random.Random, neigh_long: list, st: SolveSettings) -> list:
    live = [r for r, route in enumerate(state.routes) if route]
    if rng.random() < st.p_route_removal and len(live) > 1:
        r = rng.choice(live)
        removed = list(state.routes[r])
    else:
        customers = [c for r in live for c in state.routes[r]]
        seed_c = rng.choice(customers)
        size = rng.randint(st.cluster_min, st.cluster_max)
        removed = [seed_c] + neigh_long[seed_c][: size - 1]
    state.remove_customers(removed)
    return removed


def _recreate(state: RoutingState, removed: list, rng: random.Random, dist_depot: list) -> set:
    order = list(removed)
    mode = rng.random()
    if mode < 0.4:
        rng.shuffle(order)
    elif mode < 0.7:
        order.sort(key=lambda c: -state.dem[c])                 # biggest demand first
    else:
        order.sort(key=lambda c: -dist_depot[c])                # farthest first
    touched = set()
    for c in order:
        touched.add(state.insert_cheapest(c))
    return touched


def solve(inst: Instance, settings: SolveSettings | None = None, time_limit: float | None = None,
          seed: int | None = None, progress=None) -> SolveResult:
    st = settings or SolveSettings()
    if time_limit is not None or seed is not None:
        st = SolveSettings(**{**st.__dict__,
                              **({"time_limit": time_limit} if time_limit is not None else {}),
                              **({"seed": seed} if seed is not None else {})})
    perf = time.perf_counter
    t0 = perf()
    deadline = t0 + max(0.0, st.time_limit - st.safety_margin)
    rng = random.Random(st.seed)

    # --- preprocessing (timed) ---------------------------------------------
    dist_np = build_distance_matrix(inst)
    D = inst.depot_index
    neigh_long = build_neighbours(dist_np, D, max(st.k_neighbours, st.cluster_max))
    neigh = [row[: st.k_neighbours] for row in neigh_long]
    d = dist_np.tolist()
    dem = inst.demands.tolist()
    dist_depot = d[D]

    # --- start: Clarke-Wright + local search ---------------------------------
    cw_routes = clarke_wright(inst, dist_np, lam=st.cw_lambda)
    cur = RoutingState(d, D, dem, inst.capacity, cw_routes)
    start_cw = cur.cost
    t_cw = perf() - t0                                   # time the Clarke-Wright start was ready
    local_search(cur, neigh, deadline=deadline, rng=rng)
    cur.compact()
    t_ls = perf() - t0
    first_ls = cur.cost
    best = cur.copy()
    best_at = t_ls
    conv = [(round(t_cw, 4), start_cw), (round(t_ls, 4), best.cost)]

    T0 = st.t_start_frac * max(1, start_cw)
    T1 = st.t_end_frac * max(1, start_cw)
    span = max(1e-9, deadline - perf())
    loop_start = perf()
    it = acc = 0

    # --- iterated local search ----------------------------------------------
    while True:
        now = perf()
        if now >= deadline:
            break
        it += 1
        cand = cur.copy()
        removed = _ruin(cand, rng, neigh_long, st)
        touched = _recreate(cand, removed, rng, dist_depot)
        active = cand.customers_of(r for r in touched if r < len(cand.routes))
        active.extend(removed)
        local_search(cand, neigh, active=active, deadline=deadline, rng=rng, full_check=False)
        cand.compact()

        frac = min(1.0, (perf() - loop_start) / span)
        T = T0 * (T1 / T0) ** frac
        delta = cand.cost - cur.cost
        if delta <= 0 or rng.random() < math.exp(-delta / T):
            cur = cand
            acc += 1
        if cand.cost < best.cost:
            best = cand.copy()
            best_at = perf() - t0
            conv.append((round(best_at, 4), best.cost))
            if progress:
                progress(best_at, best.cost)

    elapsed = perf() - t0

    # --- output + independent validation (not timed) --------------------------
    ids = inst.node_ids
    routes = [[ids[D]] + [ids[c] for c in r] + [ids[D]] for r in best.routes if r]
    rep = validate_solution(inst, routes, claimed_cost=best.cost)
    return SolveResult(
        instance_name=inst.name, settings=st, routes=routes, cost=best.cost,
        vehicles=len(routes), elapsed_s=elapsed, best_found_at_s=best_at,
        convergence=conv, iterations=it, accepted=acc, start_cost_cw=start_cw,
        cost_after_first_ls=first_ls, time_first_ls_s=t_ls,
        feasible=rep.feasible, validation_errors=rep.errors,
    )
