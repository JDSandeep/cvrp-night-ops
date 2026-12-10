"""Run the engine's solve() in a background thread so the UI can show a progress bar
and a live convergence chart. Uses only engine.ils.solve's public `progress` callback."""

from __future__ import annotations

import threading
import time

import pandas as pd

from engine.cvrp_core import Instance
from engine.ils import SolveSettings, solve


class SolveJob:
    def __init__(self, inst: Instance, settings: SolveSettings):
        self.inst = inst
        self.settings = settings
        self.points = []                  # (seconds, best cost) as reported live
        self.result = None
        self.error = None
        self.started = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self.result = solve(self.inst, self.settings, progress=lambda t, c: self.points.append((t, c)))
        except Exception as e:            # reported to the user in plain words by the app
            self.error = e

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def wait(self, timeout=None):
        self._thread.join(timeout)


def roster_frame(result, inst: Instance) -> pd.DataFrame:
    """One row per vehicle, recomputed by the engine's validator figures."""
    from engine.cvrp_core import validate_solution
    rep = validate_solution(inst, result.routes, claimed_cost=result.cost)
    rows = []
    for k, (r, dist, load) in enumerate(zip(result.routes, rep.route_costs, rep.route_loads), start=1):
        rows.append({
            "Vehicle": f"V{k:02d}",
            "Stops": len(r) - 2,
            "Distance": dist,
            "Load": load,
            "Capacity": inst.capacity,
            "Load %": round(load / inst.capacity * 100, 1),
            "Sequence": " → ".join(map(str, r)),
        })
    return pd.DataFrame(rows)


def kpis(result, inst: Instance, reference_cost=None) -> dict:
    loads = []
    from engine.cvrp_core import validate_solution
    rep = validate_solution(inst, result.routes, claimed_cost=result.cost)
    loads = rep.route_loads
    gap = None
    if reference_cost:
        gap = (result.cost - reference_cost) / reference_cost * 100
    return {
        "distance": rep.total_cost,
        "vehicles": rep.vehicles_used,
        "min_vehicles": inst.min_vehicles,
        "avg_load_pct": sum(loads) / (len(loads) * inst.capacity) * 100 if loads else 0.0,
        "gap_pct": gap,
        "feasible": rep.feasible,
        "errors": rep.errors,
        "elapsed": result.elapsed_s,
        "best_at": result.best_found_at_s,
    }
