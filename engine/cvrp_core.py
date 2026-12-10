"""
cvrp_core: core engine for the single-depot Capacitated Vehicle Routing Problem.

Pure Python + NumPy. No UI code, no solver libraries.

Contents
--------
- parse_vrp(...)          read a TSPLIB-style CVRP file (path, text or bytes)
- build_distance_matrix() integer EUC_2D matrix: floor(sqrt(dx^2 + dy^2) + 0.5) per edge
- validate_solution(...)  independent feasibility check; recomputes cost from raw coordinates
- clarke_wright(...)      parallel Clarke-Wright savings with generalised savings
                          s(i, j) = d(0,i) + d(0,j) - lambda * d(i,j)
- solve_clarke_wright(...) timed wrapper: distance matrix + savings + merging, monotonic clock

Conventions
-----------
Internally every node has an index 0..n-1 in file order. Routes passed to the
validator and returned by the solver use the ORIGINAL node IDs from the file,
and each route is written in full: [depot, c1, c2, ..., ck, depot].
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "VRPFormatError",
    "Instance",
    "ValidationReport",
    "CWResult",
    "parse_vrp",
    "build_distance_matrix",
    "edge_distance",
    "route_cost",
    "validate_solution",
    "clarke_wright",
    "solve_clarke_wright",
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class VRPFormatError(ValueError):
    """Raised when an input file cannot be used. The message is written for a non-programmer."""


@dataclass(frozen=True)
class Instance:
    name: str
    capacity: int
    node_ids: tuple            # original IDs, in file order (index -> ID)
    coords: np.ndarray         # shape (n, 2), float64
    demands: np.ndarray        # shape (n,), int64; depot demand kept as read (must be 0)
    depot_index: int           # index of the depot in node_ids
    edge_weight_type: str = "EUC_2D"

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def depot_id(self) -> int:
        return self.node_ids[self.depot_index]

    @property
    def customer_indices(self) -> list:
        return [i for i in range(self.n_nodes) if i != self.depot_index]

    @property
    def customer_ids(self) -> list:
        return [self.node_ids[i] for i in self.customer_indices]

    @property
    def total_demand(self) -> int:
        return int(sum(int(self.demands[i]) for i in self.customer_indices))

    @property
    def min_vehicles(self) -> int:
        """Lower bound on vehicles: ceil(total demand / capacity)."""
        return -(-self.total_demand // self.capacity)

    def index_of(self) -> dict:
        return {nid: i for i, nid in enumerate(self.node_ids)}


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------

_SUPPORTED_WEIGHT_TYPES = {"EUC_2D"}
_SECTIONS = {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}


def _read_text(source) -> tuple:
    """Accept a file path, raw text, bytes, or a file-like object. Returns (text, label)."""
    if hasattr(source, "read"):
        data = source.read()
        label = getattr(source, "name", "uploaded file")
        source = data
    else:
        label = None
    if isinstance(source, (bytes, bytearray)):
        try:
            return bytes(source).decode("utf-8-sig"), label or "uploaded file"
        except UnicodeDecodeError:
            raise VRPFormatError(
                "The file is not plain text. Please upload a standard CVRP .vrp text file."
            ) from None
    if isinstance(source, (str, os.PathLike)):
        s = os.fspath(source)
        if "\n" not in s and os.path.isfile(s):
            try:
                with open(s, "r", encoding="utf-8-sig") as fh:
                    return fh.read(), os.path.basename(s)
            except UnicodeDecodeError:
                raise VRPFormatError(
                    f"'{os.path.basename(s)}' is not a plain-text file. "
                    "Please use a standard CVRP .vrp text file."
                ) from None
        if "\n" not in s and (s.lower().endswith(".vrp") or os.sep in s):
            raise VRPFormatError(f"Could not find the file '{s}'.")
        return s, label or "uploaded text"
    raise VRPFormatError("Unsupported input. Provide a file path, the file's text, or its bytes.")


def _to_number(token: str, what: str, line_no: int, integer: bool):
    try:
        v = float(token)
    except ValueError:
        raise VRPFormatError(
            f"Line {line_no}: expected a number for {what}, but found '{token}'."
        ) from None
    if not math.isfinite(v):
        raise VRPFormatError(f"Line {line_no}: {what} must be a finite number, found '{token}'.")
    if integer:
        if not v.is_integer():
            raise VRPFormatError(f"Line {line_no}: {what} must be a whole number, found '{token}'.")
        return int(v)
    return v


def parse_vrp(source) -> Instance:
    """Read a standard single-depot CVRP file (TSPLIB format) and check it is usable.

    Raises VRPFormatError with a plain-English message if anything is wrong.
    """
    text, label = _read_text(source)
    if not text.strip():
        raise VRPFormatError("The file is empty.")

    header: dict = {}
    section = None
    coords: dict = {}
    demands: dict = {}
    depots: list = []
    depot_terminated = False
    order: list = []
    seen_eof = False

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        first = tokens[0].upper().rstrip(":")

        if first == "EOF":
            seen_eof = True
            break

        if first in _SECTIONS:
            section = first
            continue

        if section is None or (":" in line and not tokens[0].lstrip("-").replace(".", "", 1).isdigit()):
            # Header line "KEY : VALUE"
            if ":" not in line:
                raise VRPFormatError(
                    f"Line {line_no}: could not understand '{line}'. "
                    "Header lines should look like 'CAPACITY : 100'."
                )
            key, value = line.split(":", 1)
            key, value = key.strip().upper(), value.strip()
            if key in _SECTIONS:
                section = key
                continue
            header[key] = value
            section = None
            continue

        if section == "NODE_COORD_SECTION":
            if len(tokens) < 3:
                raise VRPFormatError(
                    f"Line {line_no}: each coordinate line needs a node ID, an x value and a y value."
                )
            nid = _to_number(tokens[0], "a node ID", line_no, integer=True)
            if nid in coords:
                raise VRPFormatError(f"Node {nid} appears more than once in the coordinate list.")
            x = _to_number(tokens[1], f"the x coordinate of node {nid}", line_no, integer=False)
            y = _to_number(tokens[2], f"the y coordinate of node {nid}", line_no, integer=False)
            coords[nid] = (x, y)
            order.append(nid)
        elif section == "DEMAND_SECTION":
            if len(tokens) < 2:
                raise VRPFormatError(f"Line {line_no}: each demand line needs a node ID and a demand.")
            nid = _to_number(tokens[0], "a node ID", line_no, integer=True)
            if nid in demands:
                raise VRPFormatError(f"Node {nid} appears more than once in the demand list.")
            q = _to_number(tokens[1], f"the demand of node {nid}", line_no, integer=True)
            if q < 0:
                raise VRPFormatError(f"Node {nid} has a negative demand ({q}). Demands must be 0 or more.")
            demands[nid] = q
        elif section == "DEPOT_SECTION":
            for tok in tokens:
                v = _to_number(tok, "a depot ID", line_no, integer=True)
                if v == -1:
                    depot_terminated = True
                elif not depot_terminated:
                    depots.append(v)

    # --- header checks -----------------------------------------------------
    vtype = header.get("TYPE", "CVRP").split()[0].upper() if header.get("TYPE") else "CVRP"
    if vtype != "CVRP":
        raise VRPFormatError(f"This file is of type '{vtype}'. Only CVRP files are supported.")

    if "CAPACITY" not in header:
        raise VRPFormatError("The file does not state the vehicle CAPACITY.")
    try:
        cap_f = float(header["CAPACITY"])
    except ValueError:
        raise VRPFormatError(f"The vehicle CAPACITY '{header['CAPACITY']}' is not a number.") from None
    if not cap_f.is_integer() or cap_f <= 0:
        raise VRPFormatError(f"The vehicle CAPACITY must be a positive whole number, found '{header['CAPACITY']}'.")
    capacity = int(cap_f)

    ewt = header.get("EDGE_WEIGHT_TYPE", "").upper()
    if not ewt:
        raise VRPFormatError("The file does not state the EDGE_WEIGHT_TYPE (expected EUC_2D).")
    if ewt not in _SUPPORTED_WEIGHT_TYPES:
        raise VRPFormatError(
            f"Distance type '{ewt}' is not supported. This tool uses straight-line EUC_2D distances."
        )

    # --- section checks ----------------------------------------------------
    if not coords:
        raise VRPFormatError("The file has no NODE_COORD_SECTION (customer locations are missing).")
    if not demands:
        raise VRPFormatError("The file has no DEMAND_SECTION (customer demands are missing).")
    if not depots:
        raise VRPFormatError("The file does not name a depot (DEPOT_SECTION is missing or empty).")
    if len(depots) > 1:
        raise VRPFormatError(
            f"The file lists {len(depots)} depots ({', '.join(map(str, depots))}). Only single-depot problems are supported."
        )

    if "DIMENSION" in header:
        try:
            dim = int(float(header["DIMENSION"]))
        except ValueError:
            raise VRPFormatError(f"DIMENSION '{header['DIMENSION']}' is not a whole number.") from None
        if dim != len(coords):
            raise VRPFormatError(
                f"The file says it has {dim} nodes (DIMENSION) but lists {len(coords)} locations."
            )

    missing_dem = [i for i in order if i not in demands]
    if missing_dem:
        raise VRPFormatError(
            f"{len(missing_dem)} node(s) have a location but no demand, e.g. node {missing_dem[0]}."
        )
    extra_dem = [i for i in demands if i not in coords]
    if extra_dem:
        raise VRPFormatError(
            f"{len(extra_dem)} node(s) have a demand but no location, e.g. node {extra_dem[0]}."
        )

    depot_id = depots[0]
    if depot_id not in coords:
        raise VRPFormatError(f"The depot is node {depot_id}, but that node has no location in the file.")
    if demands[depot_id] != 0:
        raise VRPFormatError(f"The depot (node {depot_id}) has demand {demands[depot_id]}; a depot's demand must be 0.")

    if len(coords) < 2:
        raise VRPFormatError("The file contains a depot but no customers.")

    too_big = [(i, demands[i]) for i in order if i != depot_id and demands[i] > capacity]
    if too_big:
        i, q = too_big[0]
        raise VRPFormatError(
            f"{len(too_big)} customer(s) need more than one vehicle can carry "
            f"(e.g. node {i} needs {q}, capacity is {capacity}). No feasible plan exists without split deliveries."
        )

    if not seen_eof:
        # Not fatal: many files omit EOF. Kept silent on purpose.
        pass

    node_ids = tuple(order)
    xy = np.array([coords[i] for i in node_ids], dtype=np.float64)
    q = np.array([demands[i] for i in node_ids], dtype=np.int64)
    name = header.get("NAME", "") or (os.path.splitext(label)[0] if label else "instance")
    return Instance(
        name=name,
        capacity=capacity,
        node_ids=node_ids,
        coords=xy,
        demands=q,
        depot_index=node_ids.index(depot_id),
        edge_weight_type=ewt,
    )


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------

def edge_distance(a: Sequence[float], b: Sequence[float]) -> int:
    """TSPLIB EUC_2D distance for one edge: floor(sqrt(dx^2 + dy^2) + 0.5)."""
    return int(math.floor(math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) + 0.5))


def build_distance_matrix(inst_or_coords) -> np.ndarray:
    """Full n x n integer matrix of EUC_2D edge distances (int64), rounded per edge."""
    xy = inst_or_coords.coords if isinstance(inst_or_coords, Instance) else np.asarray(inst_or_coords, float)
    diff = xy[:, None, :] - xy[None, :, :]
    d = np.floor(np.sqrt((diff ** 2).sum(axis=2)) + 0.5).astype(np.int64)
    np.fill_diagonal(d, 0)
    return d


def route_cost(route_idx: Sequence[int], dist: np.ndarray) -> int:
    """Cost of a route given as internal indices, INCLUDING the depot at both ends."""
    return int(sum(int(dist[route_idx[k], route_idx[k + 1]]) for k in range(len(route_idx) - 1)))


# ---------------------------------------------------------------------------
# Independent validator
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    feasible: bool
    errors: list = field(default_factory=list)
    total_cost: int | None = None
    route_costs: list = field(default_factory=list)
    route_loads: list = field(default_factory=list)
    vehicles_used: int = 0

    def summary(self) -> str:
        if self.feasible:
            return f"FEASIBLE | cost {self.total_cost} | vehicles {self.vehicles_used}"
        return "INFEASIBLE | " + "; ".join(self.errors[:5]) + (" ..." if len(self.errors) > 5 else "")


def validate_solution(inst: Instance, routes: Iterable[Sequence[int]], claimed_cost: int | None = None,
                      max_errors: int = 50) -> ValidationReport:
    """Check a plan against the raw input. Routes use ORIGINAL node IDs and must be
    written as [depot, ..., depot]. Distances are recomputed from coordinates edge by
    edge (it does not use any precomputed matrix), so it is independent of the solver.
    Empty routes ([depot, depot]) are ignored and not counted as vehicles.
    """
    errors: list = []
    idx = inst.index_of()
    depot = inst.depot_id
    served: dict = {}
    costs, loads = [], []
    used = 0

    def err(msg):
        if len(errors) < max_errors:
            errors.append(msg)

    routes = [list(r) for r in routes]
    for r_no, r in enumerate(routes, start=1):
        if len(r) < 2:
            err(f"Route {r_no} is too short to start and end at the depot.")
            continue
        if r[0] != depot or r[-1] != depot:
            err(f"Route {r_no} does not start and end at the depot (node {depot}).")
        inner = r[1:-1]
        if not inner:
            continue  # empty route, unused vehicle
        used += 1
        load = 0
        bad = False
        for nid in inner:
            if nid == depot:
                err(f"Route {r_no} passes through the depot in the middle of the route.")
                bad = True
                continue
            if nid not in idx:
                err(f"Route {r_no} visits node {nid}, which is not in the input file.")
                bad = True
                continue
            if nid in served:
                err(f"Customer {nid} is visited more than once (routes {served[nid]} and {r_no}).")
            else:
                served[nid] = r_no
            load += int(inst.demands[idx[nid]])
        if load > inst.capacity:
            err(f"Route {r_no} carries {load}, which is over the capacity of {inst.capacity}.")
        loads.append(load)
        if not bad and all(n in idx for n in r):
            c = 0
            for a, b in zip(r[:-1], r[1:]):
                c += edge_distance(inst.coords[idx[a]], inst.coords[idx[b]])
            costs.append(c)
        else:
            costs.append(None)

    missing = [c for c in inst.customer_ids if c not in served]
    if missing:
        preview = ", ".join(map(str, missing[:10]))
        err(f"{len(missing)} customer(s) are not visited: {preview}{' ...' if len(missing) > 10 else ''}.")

    total = sum(costs) if costs and all(c is not None for c in costs) else None
    if claimed_cost is not None and total is not None and int(claimed_cost) != total:
        err(f"Reported cost {claimed_cost} does not match the recomputed cost {total}.")

    return ValidationReport(
        feasible=not errors,
        errors=errors,
        total_cost=total,
        route_costs=costs,
        route_loads=loads,
        vehicles_used=used,
    )


# ---------------------------------------------------------------------------
# Clarke-Wright savings (parallel version), written from scratch
# ---------------------------------------------------------------------------

def _sorted_savings(dist: np.ndarray, depot: int, customers: list, lam: float):
    """All customer pairs (i < j) with s = d0i + d0j - lam * dij, sorted descending.
    Ties are broken by (i, j) so the result is deterministic. Only positive savings are kept,
    because merging on a saving <= 0 would not shorten the plan."""
    c = np.asarray(customers, dtype=np.int64)
    d0 = dist[depot, c].astype(np.float64)
    sub = dist[np.ix_(c, c)].astype(np.float64)
    s = d0[:, None] + d0[None, :] - lam * sub
    iu, ju = np.triu_indices(len(c), k=1)
    vals = s[iu, ju]
    keep = vals > 0
    iu, ju, vals = iu[keep], ju[keep], vals[keep]
    # lexsort: last key is primary -> sort by -vals, then iu, then ju
    order = np.lexsort((ju, iu, -vals))
    return c[iu[order]], c[ju[order]], vals[order]


def clarke_wright(inst: Instance, dist: np.ndarray | None = None, lam: float = 1.0,
                  trace: list | None = None) -> list:
    """Parallel Clarke-Wright savings. Returns routes as lists of INTERNAL indices
    (customers only, no depot). lam = 1.0 gives the classical algorithm.

    Merge rules:
      - savings processed in descending order
      - i and j must be in different routes (same-route pairs rejected)
      - i and j must each be an endpoint (first or last customer) of their route
      - combined load must not exceed capacity

    If a list is passed as `trace`, every accepted merge is appended to it as
    (i, j, saving, route_i_before, route_j_before, merged_route) for inspection/teaching.
    """
    if dist is None:
        dist = build_distance_matrix(inst)
    depot = inst.depot_index
    customers = inst.customer_indices
    cap = inst.capacity
    dem = inst.demands

    routes: dict = {k: [i] for k, i in enumerate(customers)}     # route id -> customer list
    load: dict = {k: int(dem[i]) for k, i in enumerate(customers)}
    route_of: dict = {i: k for k, i in enumerate(customers)}       # customer -> route id

    I, J, S = _sorted_savings(dist, depot, customers, lam)
    for i, j, sv in zip(I.tolist(), J.tolist(), S.tolist()):
        ri, rj = route_of[i], route_of[j]
        if ri == rj:
            continue                                   # same route: would close a cycle
        if load[ri] + load[rj] > cap:
            continue                                   # capacity breach
        a, b = routes[ri], routes[rj]
        i_first, i_last = a[0] == i, a[-1] == i
        j_first, j_last = b[0] == j, b[-1] == j
        if not (i_first or i_last) or not (j_first or j_last):
            continue                                   # interior node: cannot link
        # Orient so that i is the tail of the first part and j the head of the second.
        if i_last and j_first:
            merged = a + b
        elif i_first and j_last:
            merged = b + a
        elif i_last and j_last:
            merged = a + b[::-1]
        else:  # i_first and j_first
            merged = a[::-1] + b
        if trace is not None:
            trace.append((i, j, sv, list(a), list(b), list(merged)))
        # keep the id of the longer route to relabel fewer customers
        keep, drop = (ri, rj) if len(a) >= len(b) else (rj, ri)
        for node in routes[drop]:
            route_of[node] = keep
        routes[keep] = merged
        load[keep] = load[ri] + load[rj]
        del routes[drop], load[drop]

    # deterministic output order: by first customer index
    return sorted(routes.values(), key=lambda r: r[0])


# ---------------------------------------------------------------------------
# Timed wrapper
# ---------------------------------------------------------------------------

@dataclass
class CWResult:
    instance_name: str
    lam: float
    routes: list               # original IDs, [depot, ..., depot]
    cost: int
    vehicles: int
    elapsed_s: float           # distance matrix + savings + merging (parsing excluded)
    best_found_at_s: float     # constructive method: best = final solution
    route_costs: list
    route_loads: list


def solve_clarke_wright(inst: Instance, lam: float = 1.0) -> CWResult:
    """Run Clarke-Wright from the parsed instance, timing every optimisation step
    (including the distance matrix) with a monotonic clock."""
    t0 = time.perf_counter()
    dist = build_distance_matrix(inst)
    routes_idx = clarke_wright(inst, dist, lam=lam)
    depot = inst.depot_index
    full = [[depot] + r + [depot] for r in routes_idx]
    costs = [route_cost(r, dist) for r in full]
    t1 = time.perf_counter()
    ids = inst.node_ids
    return CWResult(
        instance_name=inst.name,
        lam=lam,
        routes=[[ids[k] for k in r] for r in full],
        cost=int(sum(costs)),
        vehicles=len(full),
        elapsed_s=t1 - t0,
        best_found_at_s=t1 - t0,
        route_costs=costs,
        route_loads=[int(sum(int(inst.demands[k]) for k in r[1:-1])) for r in full],
    )
