"""
CVRP Night Ops: Streamlit decision-support app for the single-depot CVRP.

UI only. All optimisation is done by the engine package (engine/), which this file
imports but never modifies. Uploads live in st.session_state only (never written to
disk, never cached with st.cache_data). Every figure shown comes from the uploaded file
or from a run on it.

Run locally:   streamlit run app.py
"""

from __future__ import annotations

import hashlib
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_support.inputs import UploadError, instance_summary, load_upload
from app_support.runner import SolveJob, kpis, roster_frame
from app_support.scenarios import ScenarioError, describe, make_scenario
from engine.ils import SolveSettings

DEFAULTS = SolveSettings()                       # the engine's own default benchmark settings
ROUTE_COLOURS = ["#00E5FF", "#FF2BD6", "#B6FF3B", "#7DF9FF", "#FF7AE6", "#D8FF8A"]
BG, PANEL, GRID, TEXT, MUTED = "#05070B", "rgba(255,255,255,0.035)", "rgba(0,229,255,0.08)", "#E6F7FF", "#7C8BA1"

st.set_page_config(page_title="CVRP Night Ops", page_icon="🛰️", layout="wide")


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

def inject_css():
    st.markdown(f"""
<style>
  .stApp {{ background: radial-gradient(1200px 600px at 10% -10%, rgba(0,229,255,0.08), transparent 60%),
                       radial-gradient(900px 500px at 110% 10%, rgba(255,43,214,0.07), transparent 60%), {BG}; color:{TEXT}; }}
  section[data-testid="stSidebar"] {{ background: rgba(8,11,17,0.92); border-right: 1px solid rgba(0,229,255,0.12); }}
  h1, h2, h3 {{ letter-spacing: .02em; }}
  .hero {{ font-size: 1.9rem; font-weight: 700; margin: 0 0 .2rem 0;
           background: linear-gradient(90deg,#00E5FF,#FF2BD6 55%,#B6FF3B); -webkit-background-clip:text; color:transparent; }}
  .sub {{ color:{MUTED}; margin-bottom: 1rem; }}
  .glass {{ background:{PANEL}; border:1px solid rgba(0,229,255,0.14); border-radius:16px; padding:16px 18px;
            backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
            box-shadow: 0 0 0 1px rgba(255,255,255,0.02) inset, 0 8px 30px rgba(0,0,0,0.45); }}
  .kpi-label {{ color:{MUTED}; font-size:.78rem; text-transform:uppercase; letter-spacing:.12em; }}
  .kpi-value {{ font-size:1.9rem; font-weight:700; margin-top:.15rem; }}
  .kpi-note {{ color:{MUTED}; font-size:.8rem; margin-top:.1rem; }}
  .c-cyan {{ color:#00E5FF; text-shadow:0 0 18px rgba(0,229,255,.45); }}
  .c-mag  {{ color:#FF2BD6; text-shadow:0 0 18px rgba(255,43,214,.45); }}
  .c-lime {{ color:#B6FF3B; text-shadow:0 0 18px rgba(182,255,59,.40); }}
  .c-white{{ color:{TEXT}; }}
  .badge {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; margin-right:6px;
            border:1px solid rgba(0,229,255,.35); color:#00E5FF; background:rgba(0,229,255,.06); }}
  .badge.mag {{ border-color:rgba(255,43,214,.4); color:#FF2BD6; background:rgba(255,43,214,.06); }}
  .badge.lime {{ border-color:rgba(182,255,59,.4); color:#B6FF3B; background:rgba(182,255,59,.06); }}
  div[data-baseweb="tab-list"] button {{ font-weight:600; }}
  div[data-testid="stProgress"] > div > div > div > div {{ background: linear-gradient(90deg,#00E5FF,#FF2BD6,#B6FF3B); }}
  .stDownloadButton button, .stButton button {{ border-radius:10px; border:1px solid rgba(0,229,255,.35); }}
</style>""", unsafe_allow_html=True)


def kpi_card(label, value, note="", tone="c-cyan"):
    st.markdown(f"""<div class="glass"><div class="kpi-label">{label}</div>
<div class="kpi-value {tone}">{value}</div><div class="kpi-note">{note}</div></div>""", unsafe_allow_html=True)


def base_layout(fig, height=520, show_axes=False):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(5,7,11,0.6)",
        font=dict(color=TEXT), margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#0B1018", bordercolor="#00E5FF", font_color=TEXT),
    )
    if not show_axes:
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    else:
        fig.update_xaxes(gridcolor=GRID, zeroline=False, color=MUTED)
        fig.update_yaxes(gridcolor=GRID, zeroline=False, color=MUTED)
    return fig


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def route_map(inst, routes, height=560, title=None):
    """Schematic map from the file's own coordinates: no tiles, no axes, no labels."""
    idx = inst.index_of()
    xy = inst.coords
    fig = go.Figure()
    for k, r in enumerate(routes):
        col = ROUTE_COLOURS[k % len(ROUTE_COLOURS)]
        xs = [float(xy[idx[n], 0]) for n in r]
        ys = [float(xy[idx[n], 1]) for n in r]
        hover = [f"Vehicle V{k+1:02d} · depot" if p in (0, len(r) - 1) else
                 f"Vehicle V{k+1:02d} · stop {p} · customer {n}" for p, n in enumerate(r)]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=f"V{k+1:02d}",
                                 line=dict(color=col, width=2), marker=dict(size=5, color=col),
                                 opacity=0.9, hovertext=hover, hoverinfo="text", showlegend=False))
    if not routes:
        cx = [float(xy[i, 0]) for i in inst.customer_indices]
        cy = [float(xy[i, 1]) for i in inst.customer_indices]
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers", marker=dict(size=5, color="#7DF9FF", opacity=.7),
                                 hoverinfo="skip", showlegend=False))
    dx, dy = xy[inst.depot_index]
    fig.add_trace(go.Scatter(x=[float(dx)], y=[float(dy)], mode="markers", name="Depot",
                             marker=dict(symbol="star", size=20, color="#FFFFFF",
                                         line=dict(color="#B6FF3B", width=2)),
                             hovertext=["Depot"], hoverinfo="text", showlegend=False))
    if title:
        fig.update_layout(title=dict(text=title, font=dict(color=MUTED, size=13)))
    return base_layout(fig, height)


def convergence_fig(points, limit, height=300):
    fig = go.Figure()
    points = sorted(points)          # engine may log its first two points out of order by a few ms
    if points:
        xs = [p[0] for p in points] + ([limit] if points[-1][0] < limit else [])
        ys = [p[1] for p in points] + ([points[-1][1]] if points[-1][0] < limit else [])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#FF2BD6", width=2.5, shape="hv"),
                                 fill="tozeroy", fillcolor="rgba(255,43,214,0.06)", name="Best distance",
                                 hovertemplate="%{x:.1f} s · best %{y:,}<extra></extra>"))
        lo, hi = min(ys), max(ys)
        pad = max(1, (hi - lo) * 0.1)
        fig.update_yaxes(range=[lo - pad, hi + pad])
    fig.update_xaxes(range=[0, limit], title="seconds")
    fig.update_yaxes(title="best total distance")
    return base_layout(fig, height, show_axes=True)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def ss():
    s = st.session_state
    for key, val in {"inst": None, "upload_sig": None, "fmt": None, "fname": None, "upload_error": None,
                     "plan": None, "scenarios": [], "sweep": None}.items():
        s.setdefault(key, val)
    return s


def handle_upload(s, up):
    if up is None:
        return
    data = up.getvalue()                                      # bytes held in memory
    sig = hashlib.sha256(data).hexdigest() + str(len(data))
    if sig == s.upload_sig:
        return
    s.upload_sig, s.fname = sig, up.name
    s.plan, s.scenarios, s.sweep = None, [], None
    try:
        s.inst, s.fmt = load_upload(up.name, data)
        s.upload_error = None
    except UploadError as e:
        s.inst, s.fmt, s.upload_error = None, None, str(e)


def run_with_progress(inst, settings, label, live_chart=True):
    """Start a background solve and stream progress into the page. Returns (result, error)."""
    job = SolveJob(inst, settings)
    bar = st.progress(0.0, text=f"{label}: starting…")
    chart_ph = st.empty() if live_chart else None
    last_draw = 0.0
    while not job.done:
        time.sleep(0.25)
        el = job.elapsed()
        best = job.points[-1][1] if job.points else None
        bar.progress(min(1.0, el / settings.time_limit),
                     text=f"{label}: {el:4.1f} s of {settings.time_limit:g} s"
                          + (f" · best so far {best:,}" if best is not None else ""))
        if chart_ph is not None and el - last_draw >= 1.0:
            chart_ph.plotly_chart(convergence_fig(list(job.points), settings.time_limit),
                                  use_container_width=True, key=f"live_{label}_{el:.2f}")
            last_draw = el
    job.wait()
    bar.empty()
    if chart_ph is not None:
        chart_ph.empty()
    if job.error is not None or job.result is None:
        return None, "The optimiser stopped unexpectedly on this input. Please check the file and try again."
    return job.result, None


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def plan_tab(s, settings, mode_label, reference):
    inst = s.inst
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown(f'<span class="badge">{mode_label}</span>'
                    f'<span class="badge mag">time limit {settings.time_limit:g} s</span>'
                    f'<span class="badge lime">seed {settings.seed}</span>', unsafe_allow_html=True)
    with c2:
        go_btn = st.button("⚡ Solve", type="primary", use_container_width=True)
    if go_btn:
        res, err = run_with_progress(inst, settings, "Optimising")
        if err:
            st.error(err)
        else:
            s.plan = {"result": res, "mode": mode_label, "settings": settings}

    plan = s.plan
    k = kpis(plan["result"], inst, reference) if plan else None
    cols = st.columns(4)
    with cols[0]:
        kpi_card("Total distance", f"{k['distance']:,}" if k else "—",
                 f"best found at {k['best_at']:.1f} s of {k['elapsed']:.1f} s" if k else "press Solve", "c-cyan")
    with cols[1]:
        kpi_card("Vehicles", f"{k['vehicles']}" if k else "—",
                 f"minimum possible {inst.min_vehicles}", "c-mag")
    with cols[2]:
        kpi_card("Average load", f"{k['avg_load_pct']:.1f}%" if k else "—",
                 f"of capacity {inst.capacity:,}", "c-lime")
    with cols[3]:
        if k and k["gap_pct"] is not None:
            kpi_card("Gap to best-known", f"{k['gap_pct']:+.2f}%", f"vs reference {reference:,}", "c-white")
        else:
            kpi_card("Gap to best-known", "—", "enter a reference cost in the sidebar", "c-white")

    if plan and not k["feasible"]:
        st.error("The independent check found a problem with this plan: " + k["errors"][0])
    elif plan:
        st.caption(f"✓ Independently validated: every customer once, loads within capacity, "
                   f"routes start and end at the depot, distance recomputed = {k['distance']:,}.")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Route map")
        st.plotly_chart(route_map(inst, plan["result"].routes if plan else []), use_container_width=True)
    with right:
        st.markdown("#### Convergence")
        if plan:
            st.plotly_chart(convergence_fig(plan["result"].convergence, plan["settings"].time_limit),
                            use_container_width=True)
            r = plan["result"]
            st.caption(f"Start (Clarke-Wright) {r.start_cost_cw:,} → after local search {r.cost_after_first_ls:,} "
                       f"→ final {r.cost:,} · {r.iterations:,} ruin-and-recreate rounds")
        else:
            st.info("The best distance over time appears here while the optimiser runs.")

    if plan:
        st.markdown("#### Route roster")
        df = roster_frame(plan["result"], inst)
        st.dataframe(df, use_container_width=True, hide_index=True, height=min(520, 38 + 35 * len(df)),
                     column_config={
                         "Load %": st.column_config.ProgressColumn("Load %", min_value=0, max_value=100, format="%.1f%%"),
                         "Distance": st.column_config.NumberColumn(format="%d"),
                         "Sequence": st.column_config.TextColumn(width="large"),
                     })
        st.download_button("⬇ Download routes (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name=f"{inst.name}_routes.csv", mime="text/csv")


def scenario_tab(s, settings):
    inst = s.inst
    st.markdown("Change the operating conditions and compare against the baseline plan. "
                "Scenario results are kept apart from the benchmark run.")
    if not s.plan:
        st.info("Solve the baseline on the **Plan** tab first, so scenarios have something to be compared with.")
    with st.form("scenario"):
        a, b, c = st.columns(3)
        cap_pct = a.slider("Vehicle capacity (% of file value)", 50, 200, 100, 5,
                           help=f"100% = {inst.capacity:,} from the uploaded file")
        dem_pct = b.slider("Demand level (% of file values)", 50, 200, 100, 5)
        t_lim = c.slider("Time limit per run (s)", 1, int(DEFAULTS.time_limit), int(min(10, DEFAULTS.time_limit)))
        excl = st.multiselect("Remove customers (e.g. closed sites)", options=inst.customer_ids)
        name = st.text_input("Scenario name", value="")
        submitted = st.form_submit_button("▶ Run scenario", disabled=not s.plan)
    if submitted:
        try:
            sc_inst = make_scenario(inst, cap_pct, dem_pct, excl)
        except ScenarioError as e:
            st.error(str(e))
            sc_inst = None
        if sc_inst is not None:
            sc_set = SolveSettings(**{**settings.__dict__, "time_limit": float(t_lim)})
            res, err = run_with_progress(sc_inst, sc_set, "Scenario", live_chart=False)
            if err:
                st.error(err)
            else:
                label = name.strip() or f"Scenario {len(s.scenarios) + 1}"
                s.scenarios.append({"label": label, "desc": describe(cap_pct, dem_pct, excl),
                                    "inst": sc_inst, "result": res, "seconds": t_lim})

    if s.plan and s.scenarios:
        base = s.plan["result"]
        rows = [_compare_row("Baseline", "original data", inst, base, base)]
        rows += [_compare_row(x["label"], x["desc"], x["inst"], x["result"], base) for x in s.scenarios]
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True,
                     column_config={"Avg load %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%")})
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df["Scenario"], y=df["Distance"], name="Distance", marker_color="#00E5FF"))
        fig.add_trace(go.Scatter(x=df["Scenario"], y=df["Vehicles"], name="Vehicles", yaxis="y2",
                                 mode="markers+lines", marker=dict(size=10, color="#FF2BD6"), line=dict(color="#FF2BD6")))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="vehicles", showgrid=False, color=MUTED),
                          yaxis=dict(title="total distance"))
        st.plotly_chart(base_layout(fig, 340, show_axes=True), use_container_width=True)
        pick = st.selectbox("Show scenario routes", [x["label"] for x in s.scenarios])
        chosen = next(x for x in s.scenarios if x["label"] == pick)
        st.plotly_chart(route_map(chosen["inst"], chosen["result"].routes, 480, title=f"{pick}: {chosen['desc']}"),
                        use_container_width=True)
        if st.button("Clear scenarios"):
            s.scenarios = []


def _compare_row(label, desc, inst, res, base):
    k = kpis(res, inst)
    return {"Scenario": label, "Change": desc, "Capacity": inst.capacity, "Customers": len(inst.customer_ids),
            "Total demand": inst.total_demand, "Distance": k["distance"],
            "Δ distance %": round((res.cost - base.cost) / base.cost * 100, 2),
            "Vehicles": k["vehicles"], "Min vehicles": inst.min_vehicles,
            "Avg load %": round(k["avg_load_pct"], 1), "Feasible": "yes" if k["feasible"] else "NO",
            "Time s": round(res.elapsed_s, 1)}


def sensitivity_tab(s, settings):
    inst = s.inst
    st.markdown("Re-solve the plan at several levels of one input and see how distance and fleet size respond.")
    a, b, c = st.columns(3)
    param = a.selectbox("Input to vary", ["Vehicle capacity", "Demand level"])
    levels = b.multiselect("Levels (% of file value)", [60, 70, 80, 90, 100, 110, 120, 130, 140, 150],
                           default=[80, 90, 100, 110, 120])
    secs = c.slider("Seconds per run", 1, int(DEFAULTS.time_limit), 5)
    st.caption(f"This will take about {len(levels) * secs} s. Short runs are for comparing trends, "
               "not for the benchmark.")
    if st.button("▶ Run sweep", disabled=not levels):
        rows, bar = [], st.progress(0.0, text="Sweep starting…")
        for n, lvl in enumerate(sorted(levels)):
            bar.progress(n / len(levels), text=f"Level {lvl}% ({n + 1} of {len(levels)})")
            try:
                v = make_scenario(inst, capacity_pct=lvl) if param == "Vehicle capacity" else make_scenario(inst, demand_pct=lvl)
            except ScenarioError as e:
                rows.append({"Level %": lvl, "Capacity": None, "Distance": None, "Vehicles": None,
                             "Min vehicles": None, "Avg load %": None, "Note": str(e)})
                continue
            job = SolveJob(v, SolveSettings(**{**settings.__dict__, "time_limit": float(secs)}))
            job.wait()
            if job.result is None:
                rows.append({"Level %": lvl, "Note": "optimiser stopped unexpectedly"})
                continue
            k = kpis(job.result, v)
            rows.append({"Level %": lvl, "Capacity": v.capacity, "Total demand": v.total_demand,
                         "Distance": k["distance"], "Vehicles": k["vehicles"], "Min vehicles": v.min_vehicles,
                         "Avg load %": round(k["avg_load_pct"], 1), "Feasible": "yes" if k["feasible"] else "NO",
                         "Note": ""})
        bar.empty()
        s.sweep = {"param": param, "secs": secs, "rows": rows}
    if s.sweep:
        df = pd.DataFrame(s.sweep["rows"])
        ok = df.dropna(subset=["Distance"]) if "Distance" in df else df.iloc[0:0]
        if len(ok):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ok["Level %"], y=ok["Distance"], name="Distance", mode="lines+markers",
                                     line=dict(color="#00E5FF", width=3), marker=dict(size=9)))
            fig.add_trace(go.Scatter(x=ok["Level %"], y=ok["Vehicles"], name="Vehicles", mode="lines+markers",
                                     yaxis="y2", line=dict(color="#B6FF3B", width=2, dash="dot"), marker=dict(size=8)))
            fig.update_layout(xaxis=dict(title=f"{s.sweep['param']} (% of file value)"),
                              yaxis=dict(title="total distance"),
                              yaxis2=dict(overlaying="y", side="right", title="vehicles", showgrid=False, color=MUTED))
            st.plotly_chart(base_layout(fig, 380, show_axes=True), use_container_width=True)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"Each level solved for {s.sweep['secs']} s with the same seed and settings.")


def how_tab():
    st.markdown("""
### What the optimiser does
1. **Reads your file** and builds a table of straight-line distances. Each leg is rounded to the
   nearest whole unit before adding, per the project rules.
2. **Builds a first plan with Clarke-Wright savings.** Start with one vehicle per customer, then repeatedly
   join two routes end-to-end where it saves the most distance, as long as the vehicle is not overloaded.
3. **Polishes it with local search.** Small edits are tried between each customer and its nearest neighbours:
   reorder a route (2-opt), move one to three stops (relocate / or-opt), swap stops, exchange route tails
   (2-opt\\*), and trade short segments between vehicles (cross-exchange). Any edit that shortens the plan is kept.
4. **Escapes local traps with ruin-and-recreate.** Remove a whole route or a cluster of nearby customers, put each
   back where it costs least, polish again. A slightly worse plan is sometimes accepted early on
   (simulated-annealing rule) so the search can explore; this becomes rarer as time runs out.
5. **Stops at the time limit** and returns the best plan found. Every plan is checked independently before it
   is shown: each customer exactly once, no vehicle over capacity, all routes start and end at the depot,
   and the distance recomputed from the raw coordinates.

### Reading the outputs
- **Minimum possible vehicles** is total demand ÷ capacity, rounded up. No plan can use fewer.
- **Gap to best-known** appears only if you type a reference cost in the sidebar.
- **Scenario Lab** and **Sensitivity** re-solve modified copies of your data. They never change the baseline.

### Reproduce without the browser
```
python run_benchmark.py your_file.vrp --time 30 --seed 42
```
It runs the same engine with the same defaults and prints routes, elapsed time and when the best plan was found.
""")


def data_tab(s):
    inst = s.inst
    sm = instance_summary(inst)
    cols = st.columns(5)
    with cols[0]: kpi_card("Customers", f"{sm['customers']:,}", s.fmt or "", "c-cyan")
    with cols[1]: kpi_card("Capacity", f"{sm['capacity']:,}", "per vehicle", "c-mag")
    with cols[2]: kpi_card("Total demand", f"{sm['total_demand']:,}", "", "c-lime")
    with cols[3]: kpi_card("Min vehicles", f"{sm['min_vehicles']}", "total demand ÷ capacity", "c-white")
    with cols[4]: kpi_card("Demand range", f"{sm['demand_min']}–{sm['demand_max']}",
                           f"average {sm['demand_mean']:.1f}", "c-cyan")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Customer locations (sized by demand)")
        cx = inst.coords[inst.customer_indices]
        q = inst.demands[inst.customer_indices]
        size = 4 + 14 * (q - q.min()) / max(1, (q.max() - q.min()))
        fig = go.Figure(go.Scatter(x=cx[:, 0], y=cx[:, 1], mode="markers",
                                   marker=dict(size=size, color="#00E5FF", opacity=.55, line=dict(width=0)),
                                   hovertext=[f"customer {inst.customer_ids[i]} · demand {int(q[i])}" for i in range(len(q))],
                                   hoverinfo="text"))
        dx, dy = inst.coords[inst.depot_index]
        fig.add_trace(go.Scatter(x=[dx], y=[dy], mode="markers", hovertext=["Depot"], hoverinfo="text",
                                 marker=dict(symbol="star", size=20, color="#FFFFFF", line=dict(color="#B6FF3B", width=2))))
        fig.update_layout(showlegend=False)
        st.plotly_chart(base_layout(fig, 420), use_container_width=True)
    with b:
        st.markdown("#### Demand distribution")
        fig = go.Figure(go.Histogram(x=q, marker_color="#FF2BD6", opacity=.85, nbinsx=25))
        fig.update_xaxes(title="demand per customer")
        fig.update_yaxes(title="customers")
        st.plotly_chart(base_layout(fig, 420, show_axes=True), use_container_width=True)
    st.markdown("#### Nodes as read from the file")
    df = pd.DataFrame({"Node ID": list(inst.node_ids), "x": inst.coords[:, 0], "y": inst.coords[:, 1],
                       "Demand": inst.demands, "Role": ["Depot" if i == inst.depot_index else "Customer"
                                                        for i in range(inst.n_nodes)]})
    st.dataframe(df, use_container_width=True, hide_index=True, height=320)
    if s.plan:
        k = kpis(s.plan["result"], inst)
        st.markdown("#### Independent check of the current plan")
        st.write("**Feasible**" if k["feasible"] else "**Not feasible**: " + "; ".join(k["errors"][:5]))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    inject_css()
    s = ss()
    with st.sidebar:
        st.markdown('<div class="hero">Night Ops</div><div class="sub">Vehicle routing control room</div>',
                    unsafe_allow_html=True)
        up = st.file_uploader("Upload a CVRP instance", type=None,
                              help="A standard CVRP .vrp file or a CSV (id, x, y, demand, capacity). Any filename.")
        handle_upload(s, up)
        st.markdown("---")
        st.markdown("**Run settings**")
        t_lim = st.slider("Time limit (s)", 1, int(DEFAULTS.time_limit), int(DEFAULTS.time_limit))
        seed = st.number_input("Random seed", min_value=0, value=int(DEFAULTS.seed), step=1)
        reference = st.number_input("Reference cost for gap (optional)", min_value=0, value=0, step=1,
                                    help="Leave at 0 to hide the gap. Not used by the optimiser.")
    settings = SolveSettings(**{**DEFAULTS.__dict__, "time_limit": float(t_lim), "seed": int(seed)})
    is_default = settings == DEFAULTS
    mode_label = "Default benchmark mode" if is_default else "Custom run (not the benchmark)"

    st.markdown('<div class="hero">CVRP Night Ops</div>', unsafe_allow_html=True)
    if s.upload_error:
        st.error(s.upload_error)
    if s.inst is None:
        st.markdown('<div class="sub">Upload a routing problem in the sidebar to begin.</div>', unsafe_allow_html=True)
        return
    st.markdown(f'<div class="sub">{s.fname} · {s.fmt} · {len(s.inst.customer_ids):,} customers · '
                f'capacity {s.inst.capacity:,}</div>', unsafe_allow_html=True)

    t1, t2, t3, t4, t5 = st.tabs(["🛰️ Plan", "🧪 Scenario Lab", "📈 Sensitivity", "📘 How it works", "🗂️ Data"])
    with t1:
        plan_tab(s, settings, mode_label, reference or None)
    with t2:
        scenario_tab(s, settings)
    with t3:
        sensitivity_tab(s, settings)
    with t4:
        how_tab()
    with t5:
        data_tab(s)


try:
    main()
except Exception as _e:                      # never show a stack trace to the user
    if type(_e).__name__ in {"RerunException", "StopException", "RerunData"}:
        raise
    st.error("Something went wrong while drawing this page. Please re-upload the file or refresh the page.")
