# CVRP Night Ops: Vehicle Routing Decision-Support System

Streamlit app for the single-depot Capacitated Vehicle Routing Problem (CVRP).
Upload a standard CVRP `.vrp` file (or a CSV with `id, x, y, demand, capacity`, optional `is_depot`)
and get a validated routing plan within a 30-second optimisation limit.

## Method (all implemented in this repository, no solver libraries)
- Clarke-Wright savings start (generalised savings `d0i + d0j − λ·dij`)
- Granular local search on k-nearest neighbour lists: 2-opt, or-opt, relocate, swap, 2-opt*, cross-exchange
- Iterated local search: ruin (random route or cluster) and recreate (cheapest feasible insertion),
  simulated-annealing-style acceptance, best feasible solution kept
- Independent validator: every customer once, loads ≤ capacity, routes start/end at the depot,
  distance recomputed with per-edge `floor(sqrt(dx²+dy²) + 0.5)`

## Default benchmark mode
Original capacity, unrestricted homogeneous fleet, integer EUC_2D distance, 30 s, seed 42
(`engine.ils.SolveSettings()` defaults).

## Run without a browser
```
python run_benchmark.py path/to/file.vrp --time 30 --seed 42
```
Prints cost, vehicles, elapsed time and when the best solution was found; writes routes and a
(time, best cost) convergence log.

## Run the app locally
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

## Tests
```
python -m unittest -v tests.test_cvrp_core tests.test_search tests.test_app_support
```
Tests that need the instructor instances look in `./data/` and are skipped if absent
(instance files are not stored in this repository).

## Layout
```
engine/        pure Python + NumPy optimisation engine (no UI code)
app_support/   non-UI helpers for the app (upload parsing, scenarios, background runs)
app.py         Streamlit user interface
tests/         unit tests
```
