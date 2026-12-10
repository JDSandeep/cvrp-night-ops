"""Read an uploaded file (any filename) into an engine Instance, entirely in memory.

Accepted contents, detected from the text, not the filename:
  1. Standard CVRP .vrp (TSPLIB) text          -> engine.cvrp_core.parse_vrp
  2. A CSV table with one row per node:
       id, x, y, demand                         (required; header names are case-insensitive,
                                                 common aliases such as node / node_id are accepted)
       capacity                                 (required: same value on every row, or on the depot row only)
       is_depot                                 (optional: 1/true/yes on exactly one row;
                                                 if absent, the single row with demand 0 is the depot)
     The CSV is converted to standard CVRP text and then read by the same engine reader,
     so both formats go through identical checks.

Every failure raises UploadError with ONE plain-English sentence.
"""

from __future__ import annotations

import csv
import io
import math

from engine.cvrp_core import Instance, VRPFormatError, parse_vrp

ALIASES = {
    "id": {"id", "node", "node_id", "nodeid", "customer", "customer_id", "no", "number"},
    "x": {"x", "x_coord", "xcoord", "x coordinate", "lon_x"},
    "y": {"y", "y_coord", "ycoord", "y coordinate", "lat_y"},
    "demand": {"demand", "q", "qty", "quantity", "load"},
    "capacity": {"capacity", "vehicle_capacity", "cap", "q_max"},
    "is_depot": {"is_depot", "depot", "isdepot", "type"},
}
MAX_BYTES = 5 * 1024 * 1024


class UploadError(ValueError):
    """Plain-English problem with an uploaded file."""


def _decode(data: bytes) -> str:
    if not data:
        raise UploadError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise UploadError("The file is larger than 5 MB, which is far bigger than any CVRP instance this tool expects.")
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if "\x00" in text:
        raise UploadError("This looks like a binary file (for example Excel or PDF). Please upload a .vrp text file or a CSV.")
    return text


def _truthy(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y", "depot", "d"}


def csv_to_vrp_text(text: str, name: str = "uploaded") -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 3:
        raise UploadError("The CSV needs a header row plus at least a depot and one customer.")
    header = [h.strip().lower() for h in rows[0]]
    col = {}
    for key, names in ALIASES.items():
        for i, h in enumerate(header):
            if h in names and key not in col:
                col[key] = i
    missing = [k for k in ("id", "x", "y", "demand") if k not in col]
    if missing:
        raise UploadError(
            "The CSV is missing the column(s) " + ", ".join(missing)
            + ". Expected columns: id, x, y, demand, capacity (and optionally is_depot).")
    if "capacity" not in col:
        raise UploadError("The CSV has no capacity column, so the vehicle capacity is unknown.")

    body = rows[1:]
    caps, depots, nodes = set(), [], []
    for line_no, r in enumerate(body, start=2):
        if len(r) < len(header):
            r = r + [""] * (len(header) - len(r))
        get = lambda k: r[col[k]].strip()
        for k in ("id", "x", "y", "demand"):
            if get(k) == "":
                raise UploadError(f"Row {line_no} of the CSV has an empty {k} value.")
        nodes.append((get("id"), get("x"), get("y"), get("demand")))
        if get("capacity") != "":
            caps.add(get("capacity"))
        if "is_depot" in col and _truthy(get("is_depot")):
            depots.append(get("id"))
    if not caps:
        raise UploadError("The capacity column is empty.")
    try:
        cap_values = {float(c) for c in caps}
    except ValueError:
        raise UploadError("The capacity column contains something that is not a number.") from None
    if len(cap_values) > 1:
        raise UploadError("The capacity column has different values on different rows; a single vehicle capacity is needed.")
    cap = cap_values.pop()
    if not (math.isfinite(cap) and cap.is_integer()):
        raise UploadError("The vehicle capacity must be a whole number.")

    if "is_depot" not in col or not depots:
        zero = [n[0] for n in nodes if _is_zero(n[3])]
        if len(zero) != 1:
            raise UploadError(
                "Could not tell which row is the depot: add an is_depot column, or give exactly one row a demand of 0.")
        depots = zero
    if len(depots) > 1:
        raise UploadError("More than one row is marked as the depot; only single-depot problems are supported.")

    lines = [f"NAME : {name}", "TYPE : CVRP", f"DIMENSION : {len(nodes)}", "EDGE_WEIGHT_TYPE : EUC_2D",
             f"CAPACITY : {int(cap)}", "NODE_COORD_SECTION"]
    lines += [f"{i} {x} {y}" for i, x, y, _ in nodes]
    lines.append("DEMAND_SECTION")
    lines += [f"{i} {q}" for i, _, _, q in nodes]
    lines += ["DEPOT_SECTION", depots[0], "-1", "EOF"]
    return "\n".join(lines) + "\n"


def _is_zero(v: str) -> bool:
    try:
        return float(v) == 0
    except ValueError:
        return False


def load_upload(filename: str, data: bytes) -> tuple:
    """Return (Instance, format label). Raises UploadError with one plain sentence."""
    text = _decode(data)
    stem = (filename or "uploaded").rsplit("/", 1)[-1].rsplit(".", 1)[0] or "uploaded"
    upper = text.upper()
    try:
        if "NODE_COORD_SECTION" in upper or "DEMAND_SECTION" in upper:
            inst = parse_vrp(text)
            return inst, "CVRP text (.vrp format)"
        inst = parse_vrp(csv_to_vrp_text(text, name=stem))
        return inst, "CSV table"
    except UploadError:
        raise
    except VRPFormatError as e:
        raise UploadError(str(e)) from None
    except Exception:
        raise UploadError(
            "This file could not be read as a vehicle routing problem. "
            "Please upload a standard CVRP .vrp file or a CSV with id, x, y, demand and capacity columns.") from None


def instance_summary(inst: Instance) -> dict:
    cust = inst.customer_indices
    dem = [int(inst.demands[i]) for i in cust]
    return {
        "name": inst.name,
        "customers": len(cust),
        "capacity": inst.capacity,
        "total_demand": inst.total_demand,
        "min_vehicles": inst.min_vehicles,
        "demand_min": min(dem),
        "demand_max": max(dem),
        "demand_mean": sum(dem) / len(dem),
        "depot_id": inst.depot_id,
        "depot_xy": tuple(float(v) for v in inst.coords[inst.depot_index]),
    }
