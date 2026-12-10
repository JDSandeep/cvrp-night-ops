"""
local_search: granular local search for the CVRP. Pure Python (+ NumPy for set-up only), no UI.

Moves (all evaluated in O(1) with precomputed integer distances; each tries to
create an edge between a customer u and one of its k nearest neighbours v):

  intra-route   relocate (1 customer), or-opt (segments of 2-3), swap, 2-opt
  inter-route   relocate / or-opt, cross-exchange (segments of 1-3 each way,
                1-1 = swap), 2-opt* (two tail-exchange variants)

Search: first-improvement over a queue of "active" customers (don't-look bits).
After a move only customers on the changed routes are re-activated, so a
local search after a small perturbation touches only part of the plan.
"""

from __future__ import annotations

import random
import time

import numpy as np

__all__ = ["RoutingState", "build_neighbours", "local_search"]


def build_neighbours(dist: np.ndarray, depot: int, k: int) -> list:
    """For each node, the k nearest customers (depot excluded), as python lists."""
    n = dist.shape[0]
    d = dist.astype(np.float64).copy()
    np.fill_diagonal(d, np.inf)
    d[:, depot] = np.inf
    k = max(1, min(k, n - 2))
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    out = idx.tolist()
    out[depot] = []
    return out


class RoutingState:
    """A plan as a list of routes (customer indices, depot implicit at both ends)
    plus position/route lookup tables, loads and prefix loads."""

    __slots__ = ("d", "D", "dem", "cap", "routes", "rid", "pos", "load", "pref", "cost")

    def __init__(self, d, depot, dem, cap, routes):
        self.d = d                      # list of lists (int)
        self.D = depot
        self.dem = dem                  # list (int)
        self.cap = cap
        n = len(d)
        self.rid = [-1] * n
        self.pos = [-1] * n
        self.routes = [list(r) for r in routes if r]
        self.load = [0] * len(self.routes)
        self.pref = [None] * len(self.routes)
        for r in range(len(self.routes)):
            self._refresh(r)
        self.cost = self.compute_cost()

    # -- bookkeeping -------------------------------------------------------
    def _refresh(self, r):
        route = self.routes[r]
        rid, pos, dem = self.rid, self.pos, self.dem
        acc = 0
        pref = [0] * len(route)
        for p, c in enumerate(route):
            rid[c] = r
            pos[c] = p
            acc += dem[c]
            pref[p] = acc
        self.pref[r] = pref
        self.load[r] = acc

    def set_route(self, r, new_route):
        self.routes[r] = new_route
        self._refresh(r)

    def add_route(self, new_route):
        self.routes.append(new_route)
        self.load.append(0)
        self.pref.append(None)
        self._refresh(len(self.routes) - 1)
        return len(self.routes) - 1

    def compact(self):
        """Drop empty routes and renumber."""
        keep = [r for r in self.routes if r]
        if len(keep) != len(self.routes):
            self.routes = keep
            self.load = [0] * len(keep)
            self.pref = [None] * len(keep)
            for r in range(len(keep)):
                self._refresh(r)

    def route_len_cost(self, route):
        d, D = self.d, self.D
        if not route:
            return 0
        c = d[D][route[0]] + d[route[-1]][D]
        for a, b in zip(route, route[1:]):
            c += d[a][b]
        return c

    def compute_cost(self):
        return sum(self.route_len_cost(r) for r in self.routes)

    def copy(self):
        s = RoutingState.__new__(RoutingState)
        s.d, s.D, s.dem, s.cap = self.d, self.D, self.dem, self.cap
        s.routes = [list(r) for r in self.routes]
        s.rid = list(self.rid)
        s.pos = list(self.pos)
        s.load = list(self.load)
        s.pref = [list(p) for p in self.pref]
        s.cost = self.cost
        return s

    def customers_of(self, rs):
        out = []
        for r in rs:
            out.extend(self.routes[r])
        return out

    # -- removal / insertion used by ruin-and-recreate ------------------------
    def remove_customers(self, customers):
        """Remove customers; returns the set of route ids touched."""
        touched = {}
        for c in customers:
            touched.setdefault(self.rid[c], set()).add(c)
        for r, cs in touched.items():
            old = self.routes[r]
            new = [c for c in old if c not in cs]
            self.cost += self.route_len_cost(new) - self.route_len_cost(old)
            self.set_route(r, new)
        for c in customers:
            self.rid[c] = -1
            self.pos[c] = -1
        return set(touched)

    def insert_cheapest(self, c):
        """Insert c at its cheapest feasible position over all routes (or a new route)."""
        d, D, cap, q = self.d, self.D, self.cap, self.dem[c]
        dc = d[c]
        best = dc[D] * 2
        best_r, best_p = -1, 0
        for r, route in enumerate(self.routes):
            if not route or self.load[r] + q > cap:
                continue
            prev = D
            for p, nxt in enumerate(route):
                delta = dc[prev] + dc[nxt] - d[prev][nxt]
                if delta < best:
                    best, best_r, best_p = delta, r, p
                prev = nxt
            delta = dc[prev] + dc[D] - d[prev][D]
            if delta < best:
                best, best_r, best_p = delta, r, len(route)
        self.cost += best
        if best_r < 0:
            return self.add_route([c])
        route = self.routes[best_r]
        self.set_route(best_r, route[:best_p] + [c] + route[best_p:])
        return best_r


# ---------------------------------------------------------------------------
# Move evaluation and application
# ---------------------------------------------------------------------------

def _try_node(s: RoutingState, u: int, neigh_u: list):
    """Try all moves pairing u with each neighbour v. Apply the first improving one.
    Returns the list of route ids changed, or None."""
    d, D, cap, dem = s.d, s.D, s.cap, s.dem
    routes, rid, pos, load, pref = s.routes, s.rid, s.pos, s.load, s.pref
    du = d[u]

    ru = rid[u]
    A = routes[ru]
    pu = pos[u]
    lenA = len(A)
    pu_node = A[pu - 1] if pu > 0 else D
    nu_node = A[pu + 1] if pu < lenA - 1 else D

    for v in neigh_u:
        rv = rid[v]
        if rv < 0:
            continue
        B = routes[rv]
        pv = pos[v]
        lenB = len(B)
        pv_node = B[pv - 1] if pv > 0 else D
        nv_node = B[pv + 1] if pv < lenB - 1 else D
        duv = du[v]
        same = ru == rv

        # ---------------- relocate / or-opt (segment with u at one end) --------
        for L in (1, 2, 3):
            for forward in (True, False):
                if L == 1 and not forward:
                    break
                if forward:
                    s0, e0 = pu, pu + L - 1
                    if e0 >= lenA:
                        continue
                    other = A[e0]
                else:
                    s0, e0 = pu - L + 1, pu
                    if s0 < 0:
                        continue
                    other = A[s0]
                if same and s0 <= pv <= e0:
                    continue
                seg_load = pref[ru][e0] - (pref[ru][s0 - 1] if s0 > 0 else 0)
                if not same and load[rv] + seg_load > cap:
                    continue
                a = A[s0 - 1] if s0 > 0 else D
                b = A[e0 + 1] if e0 < lenA - 1 else D
                first, last = A[s0], A[e0]
                rem = d[a][b] - d[a][first] - d[last][b]
                # (i) after v: v, u ... other, nv
                if not (same and pv == s0 - 1):
                    delta = rem + duv + d[other][nv_node] - d[v][nv_node]
                    if delta < 0:
                        return _apply_relocate(s, ru, rv, s0, e0, u, v, True)
                # (ii) before v: pv, other ... u, v
                if not (same and pv == e0 + 1):
                    delta = rem + d[pv_node][other] + duv - d[pv_node][v]
                    if delta < 0:
                        return _apply_relocate(s, ru, rv, s0, e0, u, v, False)

        if not same:
            # ---------------- cross-exchange (segments starting at u and v) ------
            a1, a2 = pu_node, pv_node
            prefA, prefB = pref[ru], pref[rv]
            base_a = prefA[pu - 1] if pu > 0 else 0
            base_b = prefB[pv - 1] if pv > 0 else 0
            for L1 in (1, 2, 3):
                e1 = pu + L1 - 1
                if e1 >= lenA:
                    break
                s1l = A[e1]
                b1 = A[e1 + 1] if e1 < lenA - 1 else D
                q1 = prefA[e1] - base_a
                for L2 in (1, 2, 3):
                    e2 = pv + L2 - 1
                    if e2 >= lenB:
                        break
                    s2l = B[e2]
                    b2 = B[e2 + 1] if e2 < lenB - 1 else D
                    q2 = prefB[e2] - base_b
                    if load[ru] - q1 + q2 > cap or load[rv] - q2 + q1 > cap:
                        continue
                    delta = (d[a1][v] + d[s2l][b1] + d[a2][u] + d[s1l][b2]
                             - d[a1][u] - d[s1l][b1] - d[a2][v] - d[s2l][b2])
                    if delta < 0:
                        newA = A[:pu] + B[pv:e2 + 1] + A[e1 + 1:]
                        newB = B[:pv] + A[pu:e1 + 1] + B[e2 + 1:]
                        s.set_route(ru, newA)
                        s.set_route(rv, newB)
                        s.cost += delta
                        return [ru, rv]

            # ---------------- 2-opt* (tail exchange), both variants ---------------
            la_u = prefA[pu]                    # load of A[..pu]
            lb_pv = base_b                      # load of B[..pv-1]
            # V1: A' = A[..pu] + B[pv..] ; B' = B[..pv-1] + A[pu+1..]  -> edges (u,v), (pv_node, nu_node)
            if la_u + (load[rv] - lb_pv) <= cap and lb_pv + (load[ru] - la_u) <= cap:
                delta = duv + d[pv_node][nu_node] - du[nu_node] - d[pv_node][v]
                if delta < 0:
                    newA = A[:pu + 1] + B[pv:]
                    newB = B[:pv] + A[pu + 1:]
                    s.set_route(ru, newA)
                    s.set_route(rv, newB)
                    s.cost += delta
                    return [ru, rv]
            # V2: A' = A[..pu] + reversed(B[..pv]) ; B' = reversed(A[pu+1..]) + B[pv+1..]
            lb_v = prefB[pv]
            if la_u + lb_v <= cap and (load[ru] - la_u) + (load[rv] - lb_v) <= cap:
                delta = duv + d[nu_node][nv_node] - du[nu_node] - d[v][nv_node]
                if delta < 0:
                    newA = A[:pu + 1] + B[pv::-1]
                    newB = A[:pu:-1] + B[pv + 1:]
                    s.set_route(ru, newA)
                    s.set_route(rv, newB)
                    s.cost += delta
                    return [ru, rv]
        else:
            # ---------------- intra swap ----------------------------------------
            i, j = (pu, pv) if pu < pv else (pv, pu)
            x, y = A[i], A[j]
            px = A[i - 1] if i > 0 else D
            ny = A[j + 1] if j < lenA - 1 else D
            if j == i + 1:
                delta = d[px][y] + d[x][ny] - d[px][x] - d[y][ny]
            else:
                nx, py = A[i + 1], A[j - 1]
                delta = (d[px][y] + d[y][nx] + d[py][x] + d[x][ny]
                         - d[px][x] - d[x][nx] - d[py][y] - d[y][ny])
            if delta < 0:
                new = list(A)
                new[i], new[j] = y, x
                s.set_route(ru, new)
                s.cost += delta
                return [ru]
            # ---------------- intra 2-opt (two ways of creating edge u-v) ----------
            if j > i + 1:
                # reverse A[i+1..j]: edges (A[i],A[j]) and (A[i+1], ny)
                delta = d[x][y] + d[A[i + 1]][ny] - d[x][A[i + 1]] - d[y][ny]
                if delta < 0:
                    s.set_route(ru, A[:i + 1] + A[i + 1:j + 1][::-1] + A[j + 1:])
                    s.cost += delta
                    return [ru]
                # reverse A[i..j-1]: edges (px, A[j-1]) and (A[i], A[j])
                delta = d[px][A[j - 1]] + d[x][y] - d[px][x] - d[A[j - 1]][y]
                if delta < 0:
                    s.set_route(ru, A[:i] + A[i:j][::-1] + A[j:])
                    s.cost += delta
                    return [ru]
    return None


def _apply_relocate(s, ru, rv, s0, e0, u, v, after):
    A = s.routes[ru]
    seg = A[s0:e0 + 1]
    if seg[0] != u:
        seg.reverse()                    # now seg starts with u
    old_cost = s.route_len_cost(A) + (0 if ru == rv else s.route_len_cost(s.routes[rv]))
    newA = A[:s0] + A[e0 + 1:]
    B = newA if ru == rv else s.routes[rv]
    j = B.index(v)
    if after:                           # v, u ... other
        newB = B[:j + 1] + seg + B[j + 1:]
    else:                               # other ... u, v
        newB = B[:j] + seg[::-1] + B[j:]
    if ru == rv:
        s.set_route(ru, newB)
        s.cost += s.route_len_cost(newB) - old_cost
        return [ru]
    s.set_route(ru, newA)
    s.set_route(rv, newB)
    s.cost += s.route_len_cost(newA) + s.route_len_cost(newB) - old_cost
    return [ru, rv]


def local_search(s: RoutingState, neigh: list, active=None, deadline: float | None = None,
                 rng: random.Random | None = None, full_check: bool = True) -> int:
    """Improve `s` in place (or until the deadline passes). Returns number of moves applied.

    `active`: customers to start from (default: all).
    The queue only re-activates customers on changed routes, which can miss a move
    for u that became improving because a NEIGHBOUR's route changed. With
    full_check=True (default) a final pass over all customers is repeated until it
    finds nothing, so the result is a true local optimum for the neighbourhood.
    The ILS uses full_check=False after each perturbation for speed."""
    total = _queue_search(s, neigh, active, deadline, rng)
    if not full_check:
        return total
    while deadline is None or time.perf_counter() < deadline:
        moves = _queue_search(s, neigh, None, deadline, rng)   # every customer checked
        total += moves
        if moves == 0:
            break                                               # true local optimum
    return total


def _queue_search(s, neigh, active, deadline, rng) -> int:
    rng = rng or random.Random(0)
    n = len(s.d)
    if active is None:
        active = [c for c in range(n) if c != s.D and s.rid[c] >= 0]
    queue = list(dict.fromkeys(active))
    rng.shuffle(queue)
    inq = [False] * n
    for c in queue:
        inq[c] = True
    moves = 0
    counter = 0
    perf = time.perf_counter
    while queue:
        counter += 1
        if deadline is not None and (counter & 63) == 0 and perf() >= deadline:
            break
        u = queue.pop()
        inq[u] = False
        changed = _try_node(s, u, neigh[u])
        if changed is not None:
            moves += 1
            for c in s.customers_of(changed):
                if not inq[c]:
                    inq[c] = True
                    queue.append(c)
            if not inq[u] and s.rid[u] >= 0:
                inq[u] = True
                queue.append(u)
    return moves
