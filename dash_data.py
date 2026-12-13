"""dash_data.py - data layer of the dashboard (no Streamlit here, so it can be tested on its own).

record_day(day_index, cfg) runs one simulated day with the real Tower of system.py and records
a frame after every vehicle step: vehicle positions, rival position, interceptions, closed cells.
"""
import numpy as np

import config
import csp
import risk
import system
from planner import Planner

CLASS_COLOR = {"standard": "#1f77b4", "fragile": "#d62728", "hazmat": "#ff7f0e"}
VEH_COLOR = ["#2ca02c", "#9467bd", "#8c564b", "#17becf"]


class RecordingTower(system.Tower):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.frames = []

    def snap(self, note=""):
        self.frames.append({
            "veh": [tuple(v.pos) if v.active else None for v in self.vehs],
            "rival": tuple(self.rival),
            "int": self.interceptions,
            "blocked": set(self.blocked),
            "clock": max(v.clock for v in self.vehs),
            "done": len(self.parcel_res),
            "note": note,
        })

    def step(self, v):
        n_log = len(self.events_log)
        super().step(v)
        self.snap("; ".join(self.events_log[n_log:]).strip())

    def fire(self, ev, gslot):
        n_log = len(self.events_log)
        super().fire(ev, gslot)
        self.snap("EVENT: " + " | ".join(x.strip() for x in self.events_log[n_log:]))


_cache = {}


def get_context():
    """planner pair + risk model, built once."""
    if "ctx" not in _cache:
        model = risk.load_model()
        plain = Planner()
        risky = Planner(plain.base)
        _cache["ctx"] = (plain, risky, model)
    return _cache["ctx"]


def record_day(day_index, cfg):
    plain, risky, model = get_context()
    day = system.make_day(plain, day_index)
    log = []
    plain.set_blocked([])          # same resets as system.run_day
    risky.set_blocked([])
    risky.clear_risk()
    tw = RecordingTower(day, cfg, plain, risky, model, log)
    tw.snap("start of day")
    res = tw.run()
    w = plain.base
    inst = day.inst
    parcels = [{"id": i, "loc": tuple(p["loc"]), "cls": p["cls"], "earliest": p["earliest"], "latest": p["latest"],
                "vehicle": tw.assign0[i][0], "slot": tw.assign0[i][1],
                "result_slot": tw.parcel_res[i][0], "on_time": tw.parcel_res[i][1]}
               for i, p in enumerate(inst.parcels)]
    risk_map = None
    if cfg == "C2":
        m, _, _ = risk.build_risk_map(model, plain, day.weather, day.rush, day.zones)
        risk_map = np.array(m, dtype=float)
    return {
        "cfg": cfg, "day": day_index, "weather": day.weather, "rush": day.rush,
        "cost_map": np.array(w.cost_map, dtype=float), "tunnels": [tuple(map(tuple, t)) for t in w.tunnels],
        "bases": [tuple(b) for b in inst.bases], "parcels": parcels, "zones": {k: sorted(v) for k, v in day.zones.items()},
        "frames": tw.frames, "events": log, "result": res, "risk_map": risk_map,
        "caps": inst.caps, "n_slots": system.H, "cap": system.CAP,
    }


def schedule_table(rec):
    """rows: vehicle, slot -> list of parcel ids (the initial schedule)."""
    nv, ns = len(rec["bases"]), rec["n_slots"]
    grid = [[[] for _ in range(ns)] for _ in range(nv)]
    for p in rec["parcels"]:
        v, s = p["vehicle"], p["slot"]
        if s is None:
            s = 0
        grid[v][min(s, ns - 1)].append(p["id"])
    return grid


def bn_query(evidence):
    """P(delay | evidence) with the learned network (exact inference)."""
    _, _, model = get_context()
    return model.prob("delay", evidence), model.prob("delay", {})
