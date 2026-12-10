"""Tests for engine/cvrp_core.py. Run from the project root:

    python -m unittest -v tests.test_cvrp_core      (standard library only)
    python -m pytest -q tests                        (if pytest is installed)

Tests that need the instructor instances look in ./data/ and are SKIPPED
(not silently passed) when the files are absent.
"""

import ast
import itertools
import math
import os
import random
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.cvrp_core import (  # noqa: E402
    VRPFormatError, build_distance_matrix, clarke_wright, edge_distance,
    parse_vrp, solve_clarke_wright, validate_solution,
)

DATA = os.path.join(ROOT, "data")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def make_vrp(coords, demands, capacity, depot=1, ids=None, name="T"):
    ids = ids or list(range(1, len(coords) + 1))
    lines = [f"NAME : {name}", "TYPE : CVRP", f"DIMENSION : {len(coords)}",
             "EDGE_WEIGHT_TYPE : EUC_2D", f"CAPACITY : {capacity}", "NODE_COORD_SECTION"]
    lines += [f"{i}\t{x}\t{y}" for i, (x, y) in zip(ids, coords)]
    lines.append("DEMAND_SECTION")
    lines += [f"{i}\t{q}" for i, q in zip(ids, demands)]
    lines += ["DEPOT_SECTION", f" {depot}", " -1", "EOF"]
    return "\n".join(lines) + "\n"


def random_instance(rng, n_customers, cap_mode="mixed", depot_pos="random"):
    coords = [(rng.randint(0, 1000), rng.randint(0, 1000)) for _ in range(n_customers + 1)]
    if depot_pos == "corner":
        coords[0] = (0, 0)
    elif depot_pos == "centre":
        coords[0] = (500, 500)
    dem = [0] + [rng.randint(1, 100) for _ in range(n_customers)]
    if cap_mode == "tight":
        cap = max(dem)                         # many routes, some nearly single-customer
    elif cap_mode == "loose":
        cap = sum(dem)                         # one vehicle could carry everything
    else:
        cap = rng.randint(max(dem), max(max(dem), sum(dem) // 3 + 1))
    return parse_vrp(make_vrp(coords, dem, cap))


def to_full_ids(inst, routes_idx):
    d = inst.depot_index
    return [[inst.node_ids[k] for k in [d] + r + [d]] for r in routes_idx]


def brute_force_optimum(inst):
    """Exact CVRP optimum for tiny instances: Held-Karp TSP for every customer subset
    that fits in one vehicle, then a set-partition DP over subsets."""
    dist = build_distance_matrix(inst)
    custs = inst.customer_indices
    n = len(custs)
    dep = inst.depot_index
    q = [int(inst.demands[c]) for c in custs]
    full = (1 << n) - 1

    # Held-Karp: best[mask][last] = shortest depot -> ... -> custs[last] covering mask
    INF = float("inf")
    hk = [[INF] * n for _ in range(1 << n)]
    for k in range(n):
        hk[1 << k][k] = dist[dep, custs[k]]
    for mask in range(1, 1 << n):
        for last in range(n):
            v = hk[mask][last]
            if v == INF or not (mask >> last) & 1:
                continue
            for nxt in range(n):
                if (mask >> nxt) & 1:
                    continue
                m2 = mask | (1 << nxt)
                w = v + dist[custs[last], custs[nxt]]
                if w < hk[m2][nxt]:
                    hk[m2][nxt] = w
    route = [INF] * (1 << n)
    for mask in range(1, 1 << n):
        load = sum(q[k] for k in range(n) if (mask >> k) & 1)
        if load <= inst.capacity:
            route[mask] = min(hk[mask][k] + dist[custs[k], dep] for k in range(n) if (mask >> k) & 1)

    best = [INF] * (1 << n)
    best[0] = 0
    for mask in range(1, 1 << n):
        low = mask & -mask
        rest = mask ^ low
        sub = rest
        while True:
            s = sub | low
            if route[s] < INF and best[mask ^ s] + route[s] < best[mask]:
                best[mask] = best[mask ^ s] + route[s]
            if sub == 0:
                break
            sub = (sub - 1) & rest
    return int(best[full])


def brute_force_check_small(inst):
    """Independent, slower enumeration for n <= 5 (all ordered set partitions) used to
    cross-check the DP brute force itself."""
    dist = build_distance_matrix(inst)
    custs = inst.customer_indices
    dep = inst.depot_index
    best = math.inf

    def partitions(items):
        if not items:
            yield []
            return
        first, rest = items[0], items[1:]
        for p in partitions(rest):
            for k in range(len(p)):
                yield p[:k] + [[first] + p[k]] + p[k + 1:]
            yield [[first]] + p

    for part in partitions(custs):
        if any(sum(int(inst.demands[c]) for c in blk) > inst.capacity for blk in part):
            continue
        total = 0
        for blk in part:
            total += min(
                dist[dep, perm[0]] + sum(dist[perm[k], perm[k + 1]] for k in range(len(perm) - 1)) + dist[perm[-1], dep]
                for perm in itertools.permutations(blk)
            )
        best = min(best, total)
    return int(best)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------

class TestReader(unittest.TestCase):
    BASE = dict(coords=[(0, 0), (3, 4), (6, 8)], demands=[0, 5, 5], capacity=10)

    def test_parses_valid_file(self):
        inst = parse_vrp(make_vrp(**self.BASE))
        self.assertEqual(inst.capacity, 10)
        self.assertEqual(inst.depot_id, 1)
        self.assertEqual(inst.customer_ids, [2, 3])
        self.assertEqual(inst.total_demand, 10)

    def test_accepts_bytes_and_tabs_and_crlf(self):
        txt = make_vrp(**self.BASE).replace("\n", "\r\n").replace(" : ", " :\t")
        inst = parse_vrp(txt.encode("utf-8"))
        self.assertEqual(inst.n_nodes, 3)

    def test_arbitrary_ids_and_depot_not_first(self):
        inst = parse_vrp(make_vrp([(5, 5), (0, 0), (9, 9)], [3, 0, 4], 10, depot=20, ids=[10, 20, 30]))
        self.assertEqual(inst.depot_id, 20)
        self.assertEqual(sorted(inst.customer_ids), [10, 30])

    def assertPlainError(self, text, fragment):
        with self.assertRaises(VRPFormatError) as cm:
            parse_vrp(text)
        self.assertIn(fragment.lower(), str(cm.exception).lower())

    def test_errors(self):
        good = make_vrp(**self.BASE)
        self.assertPlainError("", "empty")
        self.assertPlainError(good.replace("CAPACITY : 10\n", ""), "capacity")
        self.assertPlainError(good.replace("CAPACITY : 10", "CAPACITY : ten"), "not a number")
        self.assertPlainError(good.replace("CAPACITY : 10", "CAPACITY : 0"), "positive whole number")
        self.assertPlainError(good.replace("EUC_2D", "GEO"), "not supported")
        self.assertPlainError(good.replace("DIMENSION : 3", "DIMENSION : 4"), "says it has 4 nodes")
        self.assertPlainError(good.replace("2\t3\t4", "2\t3\tfour"), "expected a number")
        self.assertPlainError(good.replace("3\t6\t8", "2\t6\t8").replace("DIMENSION : 3", "DIMENSION : 2"),
                              "more than once")
        self.assertPlainError(good.replace("3\t5\n", "3\t15\n"), "more than one vehicle can carry")
        self.assertPlainError(good.replace("3\t5\n", "3\t-5\n"), "negative demand")
        self.assertPlainError(good.replace("DEPOT_SECTION\n 1\n -1\n", ""), "depot")
        self.assertPlainError(good.replace(" 1\n -1", " 1\n 2\n -1"), "only single-depot")
        self.assertPlainError(good.replace("1\t0\n", "1\t4\n"), "depot's demand must be 0")
        self.assertPlainError(good.replace("3\t5\n", ""), "no demand")
        self.assertPlainError(good.replace("TYPE : CVRP", "TYPE : TSP"), "only cvrp")

    def test_missing_file_message(self):
        self.assertPlainError("no_such_file.vrp", "could not find")


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------

class TestDistance(unittest.TestCase):
    def test_known_values_and_rounding(self):
        self.assertEqual(edge_distance((0, 0), (3, 4)), 5)
        self.assertEqual(edge_distance((0, 0), (1, 1)), 1)        # 1.414 -> 1
        self.assertEqual(edge_distance((0, 0), (1, 2)), 2)        # 2.236 -> 2
        self.assertEqual(edge_distance((0, 0), (2, 2)), 3)        # 2.828 -> 3
        self.assertEqual(edge_distance((0, 0), (0.5, 0)), 1)      # exactly .5 rounds up

    def test_matrix_matches_scalar_formula(self):
        rng = random.Random(1)
        pts = [(rng.randint(0, 1000), rng.randint(0, 1000)) for _ in range(60)]
        d = build_distance_matrix(np.array(pts, float))
        self.assertEqual(d.dtype, np.int64)
        self.assertTrue((d == d.T).all())
        self.assertTrue((np.diag(d) == 0).all())
        for a in range(60):
            for b in range(60):
                self.assertEqual(int(d[a, b]), edge_distance(pts[a], pts[b]))


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------

class TestValidator(unittest.TestCase):
    def setUp(self):
        # depot 1 at origin; customers 2..5
        self.inst = parse_vrp(make_vrp([(0, 0), (3, 4), (6, 8), (-3, -4), (0, 10)], [0, 4, 4, 4, 4], 8))

    def test_feasible_plan_and_cost(self):
        rep = validate_solution(self.inst, [[1, 2, 3, 1], [1, 4, 5, 1]])
        self.assertTrue(rep.feasible, rep.errors)
        # 5 + 5 + 10 = 20 ; 5 + d((-3,-4),(0,10)) = 14.317 -> 14, + 10 = 29
        self.assertEqual(rep.route_costs, [20, 29])
        self.assertEqual(rep.total_cost, 49)
        self.assertEqual(rep.vehicles_used, 2)

    def test_detects_each_violation(self):
        cases = {
            "not visited": [[1, 2, 3, 1], [1, 4, 1]],
            "more than once": [[1, 2, 3, 1], [1, 4, 5, 2, 1]],
            "over the capacity": [[1, 2, 3, 4, 1], [1, 5, 1]],
            "start and end at the depot": [[2, 3, 1], [1, 4, 5, 1]],
            "not in the input file": [[1, 2, 3, 1], [1, 4, 5, 99, 1]],
            "middle of the route": [[1, 2, 1, 3, 1], [1, 4, 5, 1]],
        }
        for fragment, routes in cases.items():
            rep = validate_solution(self.inst, routes)
            self.assertFalse(rep.feasible, fragment)
            self.assertTrue(any(fragment in e for e in rep.errors), (fragment, rep.errors))

    def test_wrong_claimed_cost_is_flagged(self):
        rep = validate_solution(self.inst, [[1, 2, 3, 1], [1, 4, 5, 1]], claimed_cost=48)
        self.assertFalse(rep.feasible)

    def test_empty_routes_ignored(self):
        rep = validate_solution(self.inst, [[1, 2, 3, 1], [1, 1], [1, 4, 5, 1]])
        self.assertTrue(rep.feasible)
        self.assertEqual(rep.vehicles_used, 2)


# ---------------------------------------------------------------------------
# Clarke-Wright
# ---------------------------------------------------------------------------

class TestClarkeWright(unittest.TestCase):
    def test_random_instances_always_feasible(self):
        """300 random instances: sizes 1-150 customers, three capacity regimes,
        three depot positions, six lambda values. Every plan must pass the validator,
        the reported cost must equal the recomputed cost, and (lambda = 1) the plan
        can never be longer than serving each customer alone."""
        rng = random.Random(2026)
        lams = [0.1, 0.5, 1.0, 1.2, 1.5, 2.0]
        checked = 0
        for t in range(300):
            n = rng.choice([1, 2, 3, 5, 10, 25, 60, 150])
            inst = random_instance(rng, n, cap_mode=rng.choice(["tight", "mixed", "loose"]),
                                   depot_pos=rng.choice(["random", "corner", "centre"]))
            lam = lams[t % len(lams)]
            res = solve_clarke_wright(inst, lam=lam)
            rep = validate_solution(inst, res.routes, claimed_cost=res.cost)
            self.assertTrue(rep.feasible, (t, lam, rep.errors))
            self.assertEqual(res.vehicles, rep.vehicles_used)
            self.assertGreaterEqual(res.vehicles, inst.min_vehicles)
            if lam == 1.0:
                d = build_distance_matrix(inst)
                star = int(sum(2 * d[inst.depot_index, c] for c in inst.customer_indices))
                self.assertLessEqual(res.cost, star)
            checked += 1
        self.assertEqual(checked, 300)

    def test_merges_only_endpoints_never_splits_or_loses(self):
        rng = random.Random(7)
        inst = random_instance(rng, 80, cap_mode="mixed")
        routes = clarke_wright(inst)
        flat = [c for r in routes for c in r]
        self.assertEqual(sorted(flat), sorted(inst.customer_indices))
        for r in routes:
            self.assertLessEqual(sum(int(inst.demands[c]) for c in r), inst.capacity)

    def test_every_merge_joins_two_route_ends(self):
        """Inspect each accepted merge: different routes, i and j were endpoints before,
        they are adjacent in the merged route, load fits, savings are non-increasing."""
        rng = random.Random(99)
        for _ in range(40):
            inst = random_instance(rng, rng.choice([10, 40, 120]), cap_mode="mixed")
            trace = []
            clarke_wright(inst, lam=rng.choice([0.6, 1.0, 1.4]), trace=trace)
            last = float("inf")
            for i, j, sv, a, b, merged in trace:
                self.assertTrue(set(a).isdisjoint(b))
                self.assertIn(i, (a[0], a[-1]))
                self.assertIn(j, (b[0], b[-1]))
                pos = {c: k for k, c in enumerate(merged)}
                self.assertEqual(abs(pos[i] - pos[j]), 1)
                self.assertEqual(sorted(merged), sorted(a + b))
                self.assertLessEqual(sum(int(inst.demands[c]) for c in merged), inst.capacity)
                self.assertLessEqual(sv, last)
                self.assertGreater(sv, 0)
                last = sv

    def test_unlimited_capacity_collinear_gives_single_route(self):
        # customers on a ray from the depot: every saving is positive, one route is optimal
        inst = parse_vrp(make_vrp([(0, 0), (10, 0), (20, 0), (30, 0), (40, 0)], [0, 1, 1, 1, 1], 100))
        res = solve_clarke_wright(inst)
        self.assertEqual(res.vehicles, 1)
        self.assertEqual(res.cost, 80)

    def test_capacity_one_customer_each_when_tight(self):
        inst = parse_vrp(make_vrp([(0, 0), (10, 0), (20, 0), (30, 0)], [0, 5, 5, 5], 5))
        res = solve_clarke_wright(inst)
        self.assertEqual(res.vehicles, 3)
        self.assertEqual(res.cost, 120)

    def test_deterministic(self):
        rng = random.Random(11)
        inst = random_instance(rng, 120)
        a = solve_clarke_wright(inst, 1.1)
        b = solve_clarke_wright(inst, 1.1)
        self.assertEqual(a.routes, b.routes)
        self.assertEqual(a.cost, b.cost)

    def test_lambda_changes_savings(self):
        # with lambda large, savings become negative and no merge happens
        inst = parse_vrp(make_vrp([(0, 0), (10, 0), (0, 10)], [0, 1, 1], 10))
        self.assertEqual(solve_clarke_wright(inst, lam=1.0).vehicles, 1)   # s = 10+10-14 = 6 > 0
        self.assertEqual(solve_clarke_wright(inst, lam=2.0).vehicles, 2)   # s = 20-28 < 0


# ---------------------------------------------------------------------------
# Brute force comparison on tiny instances
# ---------------------------------------------------------------------------

class TestBruteForce(unittest.TestCase):
    def test_brute_force_dp_matches_enumeration(self):
        rng = random.Random(5)
        for _ in range(40):
            inst = random_instance(rng, rng.randint(1, 5))
            self.assertEqual(brute_force_optimum(inst), brute_force_check_small(inst))

    def test_cw_vs_optimum_on_tiny_instances(self):
        """CW must be feasible and never beat the proven optimum (a lower cost would
        mean a cost or feasibility bug). Gaps are collected and printed."""
        rng = random.Random(42)
        gaps, optimal_hits, runs = [], 0, 0
        for _ in range(150):
            n = rng.randint(2, 8)
            inst = random_instance(rng, n, cap_mode=rng.choice(["tight", "mixed", "loose"]))
            opt = brute_force_optimum(inst)
            res = solve_clarke_wright(inst, lam=1.0)
            rep = validate_solution(inst, res.routes, claimed_cost=res.cost)
            self.assertTrue(rep.feasible, rep.errors)
            self.assertGreaterEqual(res.cost, opt)
            gap = (res.cost - opt) / opt * 100 if opt else 0.0
            gaps.append(gap)
            optimal_hits += res.cost == opt
            runs += 1
        print(f"\n[brute force] {runs} tiny instances (2-8 customers): CW optimal on "
              f"{optimal_hits}, mean gap {sum(gaps)/len(gaps):.2f}%, max gap {max(gaps):.2f}%")

    def test_two_customers_cw_is_optimal(self):
        # with 2 customers CW's only choices are both optimal-checkable
        rng = random.Random(3)
        for _ in range(100):
            inst = random_instance(rng, 2)
            self.assertEqual(solve_clarke_wright(inst).cost, brute_force_optimum(inst))


# ---------------------------------------------------------------------------
# Engine purity and real instances
# ---------------------------------------------------------------------------

class TestEnginePurity(unittest.TestCase):
    def test_engine_imports_no_ui_or_solver_packages(self):
        with open(os.path.join(ROOT, "engine", "cvrp_core.py"), encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src)
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        allowed = {"__future__", "math", "os", "time", "dataclasses", "typing", "numpy"}
        self.assertTrue(mods <= allowed, f"unexpected imports: {mods - allowed}")


@unittest.skipUnless(all(os.path.exists(os.path.join(DATA, f"Instance_{k}.vrp")) for k in (1, 2, 3)),
                     "instructor instances not found in ./data")
class TestInstructorInstances(unittest.TestCase):
    def test_parse_and_cw_feasible(self):
        expected = {1: (400, 745, 21275), 2: (410, 216, 3901), 3: (428, 536, 32261)}
        for k, (n, cap, tot) in expected.items():
            inst = parse_vrp(os.path.join(DATA, f"Instance_{k}.vrp"))
            self.assertEqual((len(inst.customer_ids), inst.capacity, inst.total_demand), (n, cap, tot))
            res = solve_clarke_wright(inst)
            self.assertTrue(validate_solution(inst, res.routes, claimed_cost=res.cost).feasible)
            self.assertLess(res.elapsed_s, 30.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
