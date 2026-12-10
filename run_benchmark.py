"""Default benchmark runner (no browser). Same solver and defaults the app will use.

    python run_benchmark.py data/Instance_1.vrp data/Instance_2.vrp data/Instance_3.vrp
    python run_benchmark.py my.vrp --time 30 --seed 42 --out logs

For each file: solve (30 s, seed 42), re-validate from a fresh parse, write
<out>/<name>_routes.txt and <out>/<name>_convergence.csv, and print a summary table.
"""
import argparse
import csv
import os

from engine.cvrp_core import parse_vrp, validate_solution
from engine.ils import SolveSettings, solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--time", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="logs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for f in a.files:
        inst = parse_vrp(f)
        res = solve(inst, SolveSettings(time_limit=a.time, seed=a.seed))
        rep = validate_solution(parse_vrp(f), res.routes, claimed_cost=res.cost)   # independent re-check
        name = inst.name
        with open(os.path.join(a.out, f"{name}_convergence.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["seconds", "best_cost"])
            w.writerows(res.convergence)
        with open(os.path.join(a.out, f"{name}_routes.txt"), "w") as fh:
            fh.write(f"{name} cost {res.cost} vehicles {res.vehicles} elapsed {res.elapsed_s:.3f}s "
                     f"best_at {res.best_found_at_s:.3f}s seed {a.seed} validator {rep.summary()}\n")
            for k, (r, c, l) in enumerate(zip(res.routes, rep.route_costs, rep.route_loads), 1):
                fh.write(f"V{k:02d} dist {c} load {l}/{inst.capacity}: {' '.join(map(str, r))}\n")
        rows.append((name, res, rep, inst))
        print(f"{name}: CW {res.start_cost_cw} -> LS {res.cost_after_first_ls} ({res.time_first_ls_s:.2f}s) "
              f"-> ILS {res.cost} | iterations {res.iterations}, accepted {res.accepted} | {rep.summary()}",
              flush=True)
    print()
    print(f"{'Instance':<12}{'Cost':>9}{'Best-known':>12}{'Gap %':>8}{'Vehicles':>10}{'LB veh':>8}"
          f"{'Time s':>9}{'Best at s':>11}{'vs CW %':>9}  Feasible")
    for name, res, rep, inst in rows:
        print(f"{name:<12}{res.cost:>9}{'n/a':>12}{'n/a':>8}{res.vehicles:>10}{inst.min_vehicles:>8}"
              f"{res.elapsed_s:>9.2f}{res.best_found_at_s:>11.2f}"
              f"{(res.cost - res.start_cost_cw) / res.start_cost_cw * 100:>9.2f}  {rep.feasible}")


if __name__ == "__main__":
    main()
