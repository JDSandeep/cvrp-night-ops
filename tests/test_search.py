"""Tests for engine/local_search.py and engine/ils.py.  Run: python -m unittest -v tests.test_search"""

import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.cvrp_core import build_distance_matrix, clarke_wright, parse_vrp, validate_solution  # noqa: E402
from engine.ils import SolveSettings, solve  # noqa: E402
from engine.local_search import RoutingState, build_neighbours, local_search  # noqa: E402
from tests.test_cvrp_core import brute_force_optimum, make_vrp, random_instance  # noqa: E402

DATA = os.path.join(ROOT, "data")


def state_for(inst, routes):
    dm = build_distance_matrix(inst)
    return RoutingState(dm.tolist(), inst.depot_index, inst.demands.tolist(), inst.capacity, routes), dm


def random_feasible_routes(inst, rng):
    """A deliberately poor but feasible plan: customers in random order, cut when full."""
    cs = list(inst.customer_indices)
    rng.shuffle(cs)
    routes, cur, load = [], [], 0
    for c in cs:
        q = int(inst.demands[c])
        if load + q > inst.capacity:
            routes.append(cur)
            cur, load = [], 0
        cur.append(c)
        load += q
    if cur:
        routes.append(cur)
    return routes


def to_ids(inst, s):
    D = inst.node_ids[inst.depot_index]
    return [[D] + [inst.node_ids[c] for c in r] + [D] for r in s.routes if r]


class TestLocalSearch(unittest.TestCase):
    def test_fuzz_feasible_cost_consistent_and_never_worse(self):
        """200 random instances, random poor starting plans, k in {5, 10, 20}."""
        rng = random.Random(123)
        for t in range(200):
            inst = random_instance(rng, rng.choice([3, 8, 20, 50, 120]),
                                   cap_mode=rng.choice(["tight", "mixed", "loose"]),
                                   depot_pos=rng.choice(["random", "corner", "centre"]))
            s, dm = state_for(inst, random_feasible_routes(inst, rng))
            before = s.cost
            local_search(s, build_neighbours(dm, inst.depot_index, rng.choice([5, 10, 20])), rng=rng)
            s.compact()
            rep = validate_solution(inst, to_ids(inst, s), claimed_cost=s.cost)
            self.assertTrue(rep.feasible, (t, rep.errors))
            self.assertEqual(s.cost, s.compute_cost())
            self.assertLessEqual(s.cost, before)

    def test_result_is_local_optimum(self):
        rng = random.Random(8)
        inst = random_instance(rng, 150, cap_mode="mixed")
        s, dm = state_for(inst, random_feasible_routes(inst, rng))
        nb = build_neighbours(dm, inst.depot_index, 15)
        local_search(s, nb, rng=rng)
        self.assertEqual(local_search(s, nb, rng=rng), 0)

    def test_intra_2opt_uncrosses_a_route(self):
        # depot at origin, square visited in a crossing order 2-4-3-5
        inst = parse_vrp(make_vrp([(0, 0), (10, 0), (10, 10), (0, 10), (5, 20)], [0, 1, 1, 1, 1], 100))
        s, dm = state_for(inst, [[1, 3, 2, 4]])
        start = s.cost
        local_search(s, build_neighbours(dm, 0, 4))
        self.assertLess(s.cost, start)
        self.assertEqual(s.cost, s.compute_cost())

    def test_inter_route_moves_fix_bad_assignment(self):
        # two clusters, each route holds one customer from the wrong cluster
        coords = [(0, 0), (100, 0), (101, 2), (102, 0), (-100, 0), (-101, 2), (-102, 0)]
        inst = parse_vrp(make_vrp(coords, [0, 1, 1, 1, 1, 1, 1], 3))
        s, dm = state_for(inst, [[1, 2, 4], [3, 5, 6]])     # 2,3 east... swapped 3<->4
        local_search(s, build_neighbours(dm, 0, 5))
        groups = sorted(sorted(r) for r in s.routes if r)
        self.assertEqual(groups, [[1, 2, 3], [4, 5, 6]])

    def test_route_elimination_via_2opt_star(self):
        # two half-routes on the same ray with ample capacity should merge into one
        coords = [(0, 0), (10, 0), (20, 0), (30, 0), (40, 0)]
        inst = parse_vrp(make_vrp(coords, [0, 1, 1, 1, 1], 10))
        s, dm = state_for(inst, [[0 + 1, 2], [3, 4]])
        local_search(s, build_neighbours(dm, 0, 4))
        s.compact()
        self.assertEqual(len(s.routes), 1)
        self.assertEqual(s.cost, 80)


class TestRuinRecreate(unittest.TestCase):
    def test_remove_and_reinsert_keeps_cost_consistent(self):
        rng = random.Random(4)
        for _ in range(50):
            inst = random_instance(rng, 60, cap_mode=rng.choice(["tight", "mixed"]))
            dm = build_distance_matrix(inst)
            s, _ = state_for(inst, clarke_wright(inst, dm))
            removed = rng.sample(list(inst.customer_indices), rng.randint(1, 25))
            s.remove_customers(removed)
            self.assertEqual(s.cost, s.compute_cost())
            for c in removed:
                s.insert_cheapest(c)
            self.assertEqual(s.cost, s.compute_cost())
            self.assertTrue(validate_solution(inst, to_ids(inst, s), claimed_cost=s.cost).feasible)


class TestILS(unittest.TestCase):
    def test_solve_short_runs_feasible_and_within_budget(self):
        rng = random.Random(77)
        for t in range(12):
            inst = random_instance(rng, rng.choice([5, 30, 120]), cap_mode=rng.choice(["tight", "mixed"]))
            res = solve(inst, time_limit=0.5, seed=t)
            self.assertTrue(res.feasible, res.validation_errors)
            self.assertLessEqual(res.elapsed_s, 0.5 + 0.05)
            self.assertLessEqual(res.best_found_at_s, res.elapsed_s)
            self.assertLessEqual(res.cost, res.start_cost_cw)
            costs = [c for _, c in res.convergence]
            times = [x for x, _ in res.convergence]
            self.assertEqual(costs, sorted(costs, reverse=True))
            self.assertEqual(times, sorted(times))
            self.assertEqual(costs[-1], res.cost)

    def test_ils_vs_brute_force_on_tiny_instances(self):
        rng = random.Random(2024)
        hits, runs, worst = 0, 0, 0.0
        for _ in range(40):
            inst = random_instance(rng, rng.randint(3, 8), cap_mode=rng.choice(["tight", "mixed", "loose"]))
            opt = brute_force_optimum(inst)
            res = solve(inst, time_limit=0.25, seed=42)
            self.assertTrue(res.feasible)
            self.assertGreaterEqual(res.cost, opt)
            hits += res.cost == opt
            worst = max(worst, (res.cost - opt) / opt * 100)
            runs += 1
        print(f"\n[brute force] ILS (0.25 s each) optimal on {hits}/{runs} tiny instances; worst gap {worst:.2f}%")
        self.assertGreaterEqual(hits, runs * 0.9)

    def test_engine_modules_import_no_ui_or_solver_packages(self):
        import ast
        allowed = {"__future__", "math", "os", "time", "random", "dataclasses", "typing", "numpy"}
        for fname in ("cvrp_core.py", "local_search.py", "ils.py"):
            with open(os.path.join(ROOT, "engine", fname), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            mods = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    mods.add(node.module.split(".")[0])
            self.assertTrue(mods <= allowed, (fname, mods - allowed))


if __name__ == "__main__":
    unittest.main(verbosity=2)
