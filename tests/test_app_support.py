"""Tests for the app's non-UI helpers (app_support/) plus static checks on app.py.
Streamlit itself is not needed to run these.   python -m unittest -v tests.test_app_support"""

import ast
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app_support.inputs import UploadError, instance_summary, load_upload  # noqa: E402
from app_support.runner import SolveJob, kpis, roster_frame  # noqa: E402
from app_support.scenarios import ScenarioError, make_scenario  # noqa: E402
from engine.cvrp_core import parse_vrp, solve_clarke_wright, validate_solution  # noqa: E402
from engine.ils import SolveSettings  # noqa: E402
from tests.test_cvrp_core import make_vrp, random_instance  # noqa: E402

DATA = os.path.join(ROOT, "data")
HAVE_DATA = all(os.path.exists(os.path.join(DATA, f"Instance_{k}.vrp")) for k in (1, 2, 3))


def inst_to_csv(inst, sep=",", with_depot_col=True, shuffle_cols=False, rng=None):
    cols = ["id", "x", "y", "demand", "capacity"] + (["is_depot"] if with_depot_col else [])
    if shuffle_cols:
        rng.shuffle(cols)
    lines = [sep.join(c.upper() if rng and rng.random() < .5 else c for c in cols)]
    for i, nid in enumerate(inst.node_ids):
        row = {"id": nid, "x": int(inst.coords[i, 0]), "y": int(inst.coords[i, 1]), "demand": int(inst.demands[i]),
               "capacity": inst.capacity, "is_depot": 1 if i == inst.depot_index else 0}
        lines.append(sep.join(str(row[c]) for c in cols))
    return "\n".join(lines).encode()


class TestUpload(unittest.TestCase):
    @unittest.skipUnless(HAVE_DATA, "instances not in ./data")
    def test_vrp_accepted_under_any_filename(self):
        for k in (1, 2, 3):
            raw = open(os.path.join(DATA, f"Instance_{k}.vrp"), "rb").read()
            ref = parse_vrp(raw)
            for fname in ("x.vrp", "data.txt", "no_extension", "weird name (copy).CSV"):
                inst, fmt = load_upload(fname, raw)
                self.assertEqual(instance_summary(inst), instance_summary(ref))
                self.assertIn("vrp", fmt.lower())

    @unittest.skipUnless(HAVE_DATA, "instances not in ./data")
    def test_csv_round_trip_gives_identical_problem(self):
        rng = random.Random(1)
        for k in (1, 2, 3):
            ref = parse_vrp(os.path.join(DATA, f"Instance_{k}.vrp"))
            for sep, dep_col in ((",", True), (";", True), ("\t", False)):
                inst, fmt = load_upload("anything.dat", inst_to_csv(ref, sep, dep_col, True, rng))
                self.assertEqual(fmt, "CSV table")
                self.assertEqual(instance_summary(inst)["total_demand"], ref.total_demand)
                self.assertEqual(inst.capacity, ref.capacity)
                self.assertEqual(solve_clarke_wright(inst).cost, solve_clarke_wright(ref).cost)

    def test_bad_files_give_one_plain_sentence(self):
        good_csv = b"id,x,y,demand,capacity\n1,0,0,0,10\n2,3,4,5,10\n"
        load_upload("ok.csv", good_csv)                           # sanity: this one is fine
        cases = {
            "empty": b"",
            "binary": b"\x89PNG\r\n\x1a\n\x00\x00\x00IHDR",
            "excel-ish": b"PK\x03\x04\x14\x00\x06\x00\x08\x00\x00\x00",
            "missing cols": b"name,lat,lon\na,1,2\nb,3,4\n",
            "no capacity": b"id,x,y,demand\n1,0,0,0\n2,3,4,5\n",
            "two capacities": b"id,x,y,demand,capacity\n1,0,0,0,10\n2,3,4,5,12\n",
            "no depot": b"id,x,y,demand,capacity\n1,0,0,3,10\n2,3,4,5,10\n",
            "two depots": b"id,x,y,demand,capacity,is_depot\n1,0,0,0,10,1\n2,3,4,5,10,1\n3,1,1,1,10,0\n",
            "text": b"hello world, this is not a routing problem",
            "too big demand": b"id,x,y,demand,capacity\n1,0,0,0,10\n2,3,4,50,10\n",
            "bad number": b"id,x,y,demand,capacity\n1,0,0,0,10\n2,three,4,5,10\n",
            "broken vrp": make_vrp([(0, 0), (1, 1)], [0, 1], 5).replace("CAPACITY : 5\n", "").encode(),
            "huge": b"x" * (6 * 1024 * 1024),
        }
        for label, data in cases.items():
            with self.assertRaises(UploadError, msg=label) as cm:
                load_upload("file.whatever", data)
            msg = str(cm.exception)
            self.assertTrue(msg and "Traceback" not in msg and "\n" not in msg, (label, msg))

    def test_random_garbage_never_raises_anything_else(self):
        rng = random.Random(9)
        for _ in range(300):
            n = rng.randint(0, 400)
            kind = rng.random()
            if kind < .3:
                data = bytes(rng.randint(0, 255) for _ in range(n))
            elif kind < .6:
                data = "".join(rng.choice("0123456789,;:\t \n-.abcXYZ_") for _ in range(n)).encode()
            else:
                base = make_vrp([(rng.randint(0, 99), rng.randint(0, 99)) for _ in range(6)], [0, 1, 2, 3, 4, 5], 9)
                cut = rng.randint(0, len(base))
                data = (base[:cut] + "".join(rng.choice("x9 :\n-") for _ in range(rng.randint(0, 20))) + base[cut:]).encode()
            try:
                load_upload("f", data)
            except UploadError:
                pass


class TestScenarios(unittest.TestCase):
    def setUp(self):
        self.inst = parse_vrp(make_vrp([(0, 0), (10, 0), (0, 10), (5, 5), (9, 9)], [0, 4, 6, 3, 7], 10))

    def test_scaling_and_removal(self):
        v = make_scenario(self.inst, capacity_pct=150, demand_pct=50, exclude_ids=[3])
        self.assertEqual(v.capacity, 15)
        self.assertEqual(sorted(v.customer_ids), [2, 4, 5])
        self.assertEqual(v.total_demand, 2 + 2 + 4)               # 4->2, 3->2 (1.5 rounds up), 7->4 (3.5 up)
        self.assertEqual(self.inst.capacity, 10)                  # original untouched
        self.assertEqual(self.inst.total_demand, 20)
        res = solve_clarke_wright(v)
        self.assertTrue(validate_solution(v, res.routes).feasible)

    def test_impossible_scenarios_explained(self):
        with self.assertRaises(ScenarioError):
            make_scenario(self.inst, capacity_pct=50)            # capacity 5 < demand 7
        with self.assertRaises(ScenarioError):
            make_scenario(self.inst, exclude_ids=[1])            # depot
        with self.assertRaises(ScenarioError):
            make_scenario(self.inst, exclude_ids=[2, 3, 4, 5])

    @unittest.skipUnless(HAVE_DATA, "instances not in ./data")
    def test_slider_extremes_on_instructor_data(self):
        """The app's sliders run 50%-200%; report which extremes are possible on each file."""
        for k in (1, 2, 3):
            base = parse_vrp(os.path.join(DATA, f"Instance_{k}.vrp"))
            for cap, dem in ((50, 100), (200, 100), (100, 50), (100, 200), (50, 200)):
                try:
                    v = make_scenario(base, cap, dem)
                    self.assertLessEqual(max(int(v.demands[i]) for i in v.customer_indices), v.capacity)
                except ScenarioError as e:
                    self.assertIn("more than a full vehicle", str(e))


class TestRunner(unittest.TestCase):
    def test_background_job_kpis_and_roster(self):
        inst = random_instance(random.Random(3), 60, cap_mode="mixed")
        job = SolveJob(inst, SolveSettings(time_limit=1.0, seed=42))
        job.wait(10)
        self.assertTrue(job.done)
        self.assertIsNone(job.error)
        res = job.result
        self.assertTrue(res.feasible)
        costs = [c for _, c in job.points]
        self.assertEqual(costs, sorted(costs, reverse=True))
        df = roster_frame(res, inst)
        self.assertEqual(int(df["Distance"].sum()), res.cost)
        self.assertEqual(int(df["Load"].sum()), inst.total_demand)
        self.assertEqual(int(df["Stops"].sum()), len(inst.customer_ids))
        k = kpis(res, inst, reference_cost=res.cost)
        self.assertAlmostEqual(k["gap_pct"], 0.0)
        self.assertIsNone(kpis(res, inst)["gap_pct"])
        self.assertAlmostEqual(k["avg_load_pct"], inst.total_demand / (res.vehicles * inst.capacity) * 100)


class TestAppStatic(unittest.TestCase):
    """Checks on app.py source (Streamlit is not imported here)."""

    def setUp(self):
        with open(os.path.join(ROOT, "app.py"), encoding="utf-8") as fh:
            self.src = fh.read()
        self.tree = ast.parse(self.src)

    def _calls(self):
        out = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                f = node.func
                out.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
        return out

    def test_no_caching_or_disk_writes(self):
        calls = self._calls()
        for bad in ("cache_data", "cache_resource", "open", "to_csv_file", "write_bytes", "write_text",
                    "NamedTemporaryFile", "mkstemp"):
            self.assertNotIn(bad, calls)

    def test_five_tabs_in_order(self):
        for name in ("Plan", "Scenario Lab", "Sensitivity", "How it works", "Data"):
            self.assertIn(name, self.src)
        self.assertLess(self.src.index('"🛰️ Plan"'), self.src.index('"🗂️ Data"'))

    def test_engine_not_imported_for_modification(self):
        # app imports only public engine names; no assignment into engine modules
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    self.assertFalse(isinstance(t, ast.Attribute) and "engine" in ast.unparse(t))

    def test_time_limit_comes_from_engine_defaults(self):
        self.assertIn("DEFAULTS.time_limit", self.src)
        self.assertNotIn("30.0", self.src.replace("# ", ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
