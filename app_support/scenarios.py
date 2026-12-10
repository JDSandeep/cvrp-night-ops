"""Scenario variants of an instance, built from the uploaded data. Results of these
runs are kept separate from the default benchmark (requirement §2)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from engine.cvrp_core import Instance


class ScenarioError(ValueError):
    """Plain-English reason a scenario cannot be run."""


def make_scenario(base: Instance, capacity_pct: float = 100.0, demand_pct: float = 100.0,
                  exclude_ids=()) -> Instance:
    """Vehicle capacity and every customer demand scaled by a percentage (rounded half up,
    customers keep at least 1); listed customers removed (e.g. closed sites)."""
    cap = int(math.floor(base.capacity * capacity_pct / 100.0 + 0.5))
    if cap < 1:
        raise ScenarioError("That capacity setting leaves vehicles with no room at all.")
    excl = set(exclude_ids)
    if base.depot_id in excl:
        raise ScenarioError("The depot cannot be removed.")
    keep = [i for i, nid in enumerate(base.node_ids) if nid not in excl]
    if len(keep) < 2:
        raise ScenarioError("Removing those customers leaves nothing to deliver.")
    dem = base.demands.astype(np.int64).copy()
    for i in range(len(dem)):
        if i != base.depot_index:
            dem[i] = max(1, int(math.floor(dem[i] * demand_pct / 100.0 + 0.5)))
    over = [base.node_ids[i] for i in keep if i != base.depot_index and dem[i] > cap]
    if over:
        raise ScenarioError(
            f"{len(over)} customer(s) would need more than a full vehicle (e.g. customer {over[0]} "
            f"needs {int(dem[base.node_ids.index(over[0])])}, capacity would be {cap}). "
            "Raise the capacity or lower the demand level.")
    ids = tuple(base.node_ids[i] for i in keep)
    return dataclasses.replace(
        base,
        name=f"{base.name} [scenario]",
        capacity=cap,
        node_ids=ids,
        coords=base.coords[keep].copy(),
        demands=dem[keep].copy(),
        depot_index=ids.index(base.depot_id),
    )


def describe(capacity_pct, demand_pct, exclude_ids) -> str:
    parts = []
    if capacity_pct != 100:
        parts.append(f"capacity {capacity_pct:g}%")
    if demand_pct != 100:
        parts.append(f"demand {demand_pct:g}%")
    if exclude_ids:
        parts.append(f"{len(exclude_ids)} customer(s) removed")
    return ", ".join(parts) or "original data"
