"""dashboard.py - Control Tower dashboard (Streamlit).

    streamlit run dashboard.py

Tabs: Map and routes (replay a simulated day step by step) | Schedule (CSP) | Risk (Bayesian network) |
      Rival (Task 1 + live rival) | Dispatcher (LLM tools). The stamp line is on every screen.
Run  python run_all.py  once first (the dashboard reads results/task3_cpts.json and the result files).
"""
import json
import os
import warnings

warnings.filterwarnings("ignore")
import streamlit as st

import config
import dash_data as dd
import dash_plots as dp

STAMP = config.STAMP
RES = "results"

st.set_page_config(page_title="Delivery Control Tower", layout="wide")


def stamp():
    st.caption(STAMP)


@st.cache_resource(show_spinner="loading city, planner and risk model ...")
def _ctx():
    return dd.get_context()


@st.cache_data(show_spinner="simulating the day (about 10-20 s) ...")
def _record(day, cfg):
    _ctx()
    return dd.record_day(day, cfg)


def _read(name):
    p = os.path.join(RES, name)
    if os.path.exists(p):
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read()
    return None


st.title("Smart City Delivery Control Tower")
stamp()
if not os.path.exists(os.path.join(RES, "task3_cpts.json")):
    st.error("results/task3_cpts.json is missing. Run  python run_all.py  (or python risk.py) first.")
    st.stop()
_ctx()

with st.sidebar:
    st.header("Simulated day")
    n_days = 20
    day = st.number_input("day", 0, n_days - 1, 3, 1)
    cfg = st.radio("configuration", ["C0", "C1", "C2"], index=1,
                   format_func=lambda c: {"C0": "C0 OEL planner only", "C1": "C1 + CSP schedule",
                                          "C2": "C2 + risk-aware costs"}[c])
    st.caption("C0 has no schedule; C2 shows the risk map. Same day = same parcels, weather and rival start.")
    st.divider()
    st.caption(STAMP)

rec = _record(int(day), cfg)
res = rec["result"]

tabs = st.tabs(["Map and routes", "Schedule (CSP)", "Risk (Bayesian network)", "Rival", "Dispatcher (LLM)"])

# ------------------------------------------------------------------ map
with tabs[0]:
    stamp()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("on-time rate", f"{res['on_time']:.2f}")
    c2.metric("total route cost", f"{res['cost']:.0f}")
    c3.metric("rival interceptions", res["interceptions"])
    c4.metric("replans", res["replans"])
    nf = len(rec["frames"])
    k = st.slider("step of the day (replay)", 0, nf - 1, nf // 2)
    o1, o2, o3, o4 = st.columns(4)
    trails = o1.checkbox("vehicle trails", True)
    zones = o2.checkbox("risk zones", True)
    parcels = o3.checkbox("parcels", True)
    riskmap = o4.checkbox("risk map (C2 only)", cfg == "C2", disabled=cfg != "C2")
    pc1, pc2 = st.columns([1, 2])
    play = pc1.button("▶ Play from this step")
    speed = pc2.select_slider("animation speed (steps per frame)", options=[1, 2, 3, 5, 8], value=3)
    left, right = st.columns([3, 2])
    with left:
        map_slot = st.empty()
        map_slot.pyplot(dp.draw_map(rec, k, trails=trails, show_zones=zones, show_risk=riskmap and cfg == "C2",
                                    show_parcels=parcels), clear_figure=True)
    with right:
        note_slot = st.empty()
        note = rec["frames"][k]["note"]
        if note:
            note_slot.info(note)
        st.pyplot(dp.draw_progress(rec, vertical=True), clear_figure=True)
        with st.expander("Events of the day", expanded=True):
            for line in rec["events"]:
                st.text(line)
    if play:                                   # animation: redraw the map every `speed` steps
        import time
        for kk in range(k, nf, speed):
            map_slot.pyplot(dp.draw_map(rec, kk, trails=trails, show_zones=zones, show_risk=riskmap and cfg == "C2",
                                        show_parcels=parcels), clear_figure=True)
            n2 = rec["frames"][kk]["note"]
            note_slot.info(n2) if n2 else note_slot.empty()
            time.sleep(0.03)
    stamp()

# ------------------------------------------------------------------ schedule
with tabs[1]:
    stamp()
    if cfg == "C0":
        st.warning("C0 has no schedule (each parcel goes to the nearest capable vehicle). Choose C1 or C2 in the sidebar for the CSP schedule.")
    grid = dd.schedule_table(rec)
    sl, sr = st.columns([3, 2])
    sl.pyplot(dp.draw_schedule(rec, grid), clear_figure=True)
    rows = [{"parcel": p["id"], "class": p["cls"], "window": f"{p['earliest']}-{p['latest']}", "vehicle": p["vehicle"],
             "slot planned": p["slot"], "slot delivered": p["result_slot"], "on time": p["on_time"]} for p in rec["parcels"]]
    sr.dataframe(rows, use_container_width=True, height=300)
    rep = _read("task2_report.txt")
    if rep:
        with st.expander("Task 2 results (backtracking vs min-conflicts)"):
            st.code(rep)
    stamp()

# ------------------------------------------------------------------ risk
with tabs[2]:
    stamp()
    st.info("Task 3 tool. Only configuration C2 uses this risk model for its route costs; C0 and C1 do not. "
            "Here you can explore the Bayesian network on its own.")
    st.write("Exact inference with pgmpy on the network learned from 5000 simulated deliveries. State 1 = rain / rush hour / "
             "congested / active.")
    names = ["weather", "rush_hour", "sensor_outage", "roadworks", "congestion"]
    cols = st.columns(len(names))
    ev = {}
    for col, nme in zip(cols, names):
        ch = col.selectbox(nme, ["unknown", "0", "1"], key="bn_" + nme)
        if ch != "unknown":
            ev[nme] = int(ch)
    p, p0 = dd.bn_query(ev)
    m1, m2, m3 = st.columns(3)
    m1.metric("P(delay | evidence)", f"{p:.3f}")
    m2.metric("P(delay) without evidence", f"{p0:.3f}")
    m3.metric("route cost multiplier 1 + lambda * P", f"{1 + dd.risk.LAM * p:.2f}")
    st.caption(f"lambda = {dd.risk.LAM}")
    rep = _read("task3_report.txt")
    if rep:
        with st.expander("Task 3 report (tables, inference, rejection sampling, risk-aware planning)"):
            st.code(rep)
    c1, c2 = st.columns(2)
    for col, f in ((c1, "task3_graph.png"), (c2, "task3_route.png")):
        pth = os.path.join(RES, f)
        if os.path.exists(pth):
            col.image(pth, width=480)
    stamp()

# ------------------------------------------------------------------ rival
with tabs[3]:
    stamp()
    st.write("Rival agent: interceptor, Minimax / Alpha-Beta search (Task 1). In the day simulation the rival chases the nearest vehicle.")
    st.pyplot(dp.draw_progress(rec), clear_figure=True)
    rep = _read("task1_report.txt")
    if rep:
        with st.expander("Task 1 results (nodes per depth, weight tuning, 100 games with CIs, replans)", expanded=True):
            st.code(rep)
    c1, c2 = st.columns(2)
    for col, f in ((c1, "task1_nodes.png"), (c2, "task1_results.png")):
        pth = os.path.join(RES, f)
        if os.path.exists(pth):
            col.image(pth, width=480)
    stamp()

# ------------------------------------------------------------------ dispatcher
with tabs[4]:
    stamp()
    st.write("LLM dispatcher with four tools: plan_route, simulate, reschedule, query_risk. Saved results of the 10-request test:")
    pth = os.path.join(RES, "task4_dispatcher.json")
    if os.path.exists(pth):
        with open(pth) as f:
            d = json.load(f)
        import dispatcher as dsp
        rows = []
        for i, (a, b) in enumerate(zip(d["no_validation"], d["with_validation"])):
            rows.append({"#": i + 1, "request": dsp.REQUESTS[i]["text"], "no validation": "ok" if a["success"] else "FAIL",
                         "with validation": "ok" if b["success"] else "FAIL",
                         "issues": "; ".join(a["reasons"] + b["reasons"])[:120]})
        st.dataframe(rows, use_container_width=True)
        tr = _read("task4_dispatcher_traces.txt")
        if tr:
            with st.expander("Traces (Reason / Act / Sense)"):
                st.code(tr)
    st.subheader("Try a request live")
    key_ok = bool(os.environ.get("GEMINI_API_KEY"))
    if not key_ok:
        st.info("Set GEMINI_API_KEY before starting the dashboard to try live requests.")
    text = st.text_input("request", "Plan the cheapest route, then simulate it and tell me the expected cost.")
    validate = st.checkbox("validation layer on", True)
    if st.button("send", disabled=not key_ok):
        import dispatcher as dsp
        from llm_agent import Gemini
        with st.spinner("asking the LLM ..."):
            try:
                dsp.state()
                disp = dsp.Dispatcher(validate=validate)
                final, trace = dsp.run_agent(Gemini(), text, disp)
                for i, t in enumerate(trace, 1):
                    st.markdown(f"**Step {i}** thought: {t['thought']}")
                    st.code(f"{t['action']} {json.dumps(t['args'])}\n-> {t['observation']}")
                st.success(f"final answer: {final}")
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")
    stamp()
