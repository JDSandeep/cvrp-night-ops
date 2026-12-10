"""Run Clarke-Wright on .vrp files and print cost, routes, vehicles and runtime.

    python run_cw.py data/Instance_1.vrp data/Instance_2.vrp data/Instance_3.vrp [--lam 1.0]
"""
import argparse
import time

from engine.cvrp_core import parse_vrp, solve_clarke_wright, validate_solution


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--lam", type=float, default=1.0, help="generalised savings lambda (1.0 = classic)")
    ap.add_argument("--quiet-routes", action="store_true")
    a = ap.parse_args()
    for f in a.files:
        t = time.perf_counter()
        inst = parse_vrp(f)
        parse_s = time.perf_counter() - t
        res = solve_clarke_wright(inst, lam=a.lam)
        rep = validate_solution(inst, res.routes, claimed_cost=res.cost)
        print("=" * 78)
        print(f"{inst.name} | customers {len(inst.customer_ids)} | capacity {inst.capacity} | "
              f"lambda {res.lam}")
        print(f"cost {res.cost} | vehicles {res.vehicles} (lower bound {inst.min_vehicles}) | "
              f"optimisation time {res.elapsed_s*1000:.1f} ms (parse {parse_s*1000:.1f} ms, excluded)")
        print(f"validator: {rep.summary()}")
        util = [l / inst.capacity * 100 for l in res.route_loads]
        print(f"capacity utilisation: mean {sum(util)/len(util):.1f}% | min {min(util):.1f}% | max {max(util):.1f}%")
        if not a.quiet_routes:
            for k, (r, c, l) in enumerate(zip(res.routes, res.route_costs, res.route_loads), 1):
                print(f"  V{k:02d} dist {c:6d} load {l:4d}/{inst.capacity} : {' '.join(map(str, r))}")


if __name__ == "__main__":
    main()
