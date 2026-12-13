"""system.py - Task 4: integrated control tower (daily simulation) and the C0 / C1 / C2 comparison.

One simulated day
  * parcels for the day (csp.build_instance), day conditions (rain, rush hour, two local risk zones)
  * C0  OEL planner only      : every parcel goes to the nearest capable vehicle, routes by plan(); no schedule
  * C1  C0 + CSP scheduling   : the CSP gives every parcel a (vehicle, slot); each trip is routed by plan()
  * C2  C1 + risk-aware costs : the planner uses cost * (1 + lambda * P(delay)) from the Bayesian network (Task 3)
  * vehicles drive with slips, wind and zone effects; one rival (interceptor) chases them; vehicles step aside with a
    2-ply adversarial look-ahead when the rival is close (same idea as Task 1)
  * the three disruption events of the instance fire during the day; C1 and C2 re-run the CSP, C0 only re-routes

Run:  python system.py     (writes results/task4_*)
Other modules:  from system import Tower, make_day, run_day
"""
import csv
import math
import os
import time
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import csp
import risk
from world import MOVES, PERP
from planner import Planner
from heuristics import dist_to_target
from simulator import start_component

OUT = "results"
N_DAYS = 20                 # simulated days (spec: at least 10)
INTERCEPT_DELAY = 15.0      # time lost (cost units) when the rival catches a vehicle
EVADE_RANGE = 3             # the vehicle looks ahead against the rival when it is this close (Manhattan)
RIVAL_SPEED = 0.6
MAX_EVENTS = 20000          # safety limit of the event loop
CSP_NODES = 20000           # assignments backtracking may try per re-schedule (a node limit, not a time limit: same result on every machine)
CSP_STEPS = 4000            # min-conflicts steps per re-schedule
EXT = csp.EXT
SLOT_EXEC = 100.0           # length of a time slot when driving (the CSP plans with nominal costs, see report)
H, SLOT, CAP = EXT["horizon_slots"], SLOT_EXEC, EXT["vehicle_capacity"]
CONFIGS = ["C0", "C1", "C2"]
CONFIG_NAMES = {"C0": "C0 OEL planner only", "C1": "C1 = C0 + CSP schedule", "C2": "C2 = C1 + risk-aware costs"}


# ================================================================ one day: data
class Day:
    pass


def make_day(planner, index):
    planner.set_blocked([])          # a day always starts on the clean city (the previous day's road closure and
    planner.clear_risk()             # risk costs must not leak into this day's parcels or cost matrix)
    rng = np.random.default_rng(config.seed_from_ids(f"|day|{index}"))
    inst = csp.build_instance(planner, EXT["parcels_per_day"], f"day{index}")
    d = Day()
    d.index, d.inst, d.rng_seed = index, inst, int(rng.integers(1 << 31))
    d.weather, d.rush = int(rng.random() < risk.P_RAIN), int(rng.random() < risk.P_RUSH)
    n = planner.base.n
    d.zones = {}
    for e in risk.EXTRAS:
        r0, c0 = inst.parcels[int(rng.integers(inst.n))]["loc"]
        d.zones[e] = {(r, c) for r in range(r0 - 2, r0 + 3) for c in range(c0 - 2, c0 + 3) if 0 <= r < n and 0 <= c < n}
    # per-cell true conditions for this day (the simulator knows them; the planner only sees P(delay))
    d.mult = np.ones((n, n))
    d.slip = np.full((n, n), planner.base.slip_p * (risk.RAIN_SLIP_MULT if d.weather else 1.0))
    for r in range(n):
        for c in range(n):
            ctx = {"weather": d.weather, "rush_hour": d.rush}
            for e in risk.EXTRAS:
                ctx[e] = int((r, c) in d.zones[e])
            cong = rng.random() < risk.TripSimulator.p_congestion(ctx)
            m = 1.0 + risk.COST_CONGESTION * cong
            for e in risk.EXTRAS:
                if ctx[e]:
                    m += risk.EFFECTS[e]["cost"]
                    d.slip[r, c] += risk.EFFECTS[e]["slip"]
            d.mult[r, c] = m
    d.slip = np.minimum(d.slip, 0.9)
    comp = sorted(start_component(planner.base))
    far = [p for p in comp if all(abs(p[0] - b[0]) + abs(p[1] - b[1]) >= 8 for b in inst.bases)]
    d.rival_start = far[int(rng.integers(len(far)))] if far else comp[int(rng.integers(len(comp)))]
    return d


# ================================================================ the tower
class Veh:
    def __init__(self, i, base):
        self.id, self.pos, self.clock, self.cost = i, tuple(base), 0.0, 0.0
        self.stops, self.path, self.active, self.load = [], [], True, {}
        self.done, self.replans = 0, 0


class Tower:
    def __init__(self, day, cfg, plain, risky, model, log=None):
        self.day, self.cfg, self.inst = day, cfg, day.inst
        self.planner = risky if cfg == "C2" else plain
        self.plain, self.risky, self.model = plain, risky, model
        self.world = plain.base
        self.rng = np.random.default_rng(day.rng_seed)
        self.vehs = [Veh(i, b) for i, b in enumerate(self.inst.bases)]
        self.blocked = set()
        self.parcel_res = {}                 # pid -> (slot delivered, on_time)
        self.rival = day.rival_start
        self.swarm_until = -1.0
        self.interceptions = 0
        self.events_log = log if log is not None else []
        self.togo = {}
        self.sched_calls = 0
        self.fallbacks = 0
        self.wait_cost = 0.0
        self.fired = set()
        if cfg == "C2":
            m, _, _ = risk.build_risk_map(model, plain, day.weather, day.rush, day.zones)
            self.risky.set_risk(m)

    # ---------------- planning of the work of each vehicle
    def cells(self, pids):
        return [tuple(self.inst.parcels[p]["loc"]) for p in pids]

    def order_stops(self, v, pids, min_slot):
        """plan() decides the visiting order of the trip's parcel cells; parcels on one cell form one stop."""
        by_cell = {}
        for p in pids:
            by_cell.setdefault(tuple(self.inst.parcels[p]["loc"]), []).append(p)
        route = self.planner.plan(v.pos, list(by_cell))
        seq = [c for c in route.order if c in by_cell] + [c for c in by_cell if c not in route.order]
        return [{"cell": c, "pids": by_cell[c], "min_slot": min_slot} for c in seq]

    def build_work(self, assign, pids):
        """assign: pid -> (vehicle, slot) for C1/C2, or pid -> (vehicle, None) for C0."""
        for v in self.vehs:
            v.stops, v.path = [], []
            if not v.active:
                continue
            mine = [p for p in pids if assign[p][0] == v.id]
            if self.cfg == "C0":
                if mine:
                    v.stops = self.order_stops(v, mine, 0)
                continue
            by_slot = {}
            for p in mine:
                by_slot.setdefault(assign[p][1], []).append(p)
            saved = v.pos
            for s in sorted(by_slot):
                st = self.order_stops(v, by_slot[s], s)
                v.stops += st
                v.pos = st[-1]["cell"] if st else v.pos
            v.pos = saved

    def remaining(self):
        return [p for p in range(self.inst.n) if p not in self.parcel_res]

    def schedule(self, pids, s_now, banned):
        """C0: nearest capable vehicle. C1 / C2: CSP, with fallbacks if the CSP cannot be solved in time."""
        inst = self.inst
        self.sched_calls += 1
        if self.cfg == "C0":
            out = {}
            for p in pids:
                cls = inst.parcels[p]["cls"]
                cand = [v for v in self.vehs if v.active and v.id not in banned and cls in inst.caps[v.id]]
                v = min(cand, key=lambda v: self.planner.cost(v.pos, tuple(inst.parcels[p]["loc"])))
                out[p] = (v.id, None)
            return out
        sub = []
        for k, p in enumerate(pids):
            q = dict(inst.parcels[p])
            q["earliest"] = max(q["earliest"], s_now)
            q["latest"] = max(q["latest"], min(H - 1, s_now + EXT["time_window_width_slots"] - 1))
            sub.append(q)
        C = inst.C[np.ix_(pids, pids)]
        si = csp.CSPInstance(sub, C, inst.nv, H, inst.cap, inst.bays, inst.caps, inst.windy, name="sub")
        for b in banned:
            si.dom[:, b, :] = False
        if all(si.dom[q].any() for q in range(len(sub))):
            r = csp.backtracking(si, time_limit=1e9, node_limit=CSP_NODES)
            method = "backtracking"
            if r["status"] != "solved":
                r = csp.min_conflicts(si, max_steps=CSP_STEPS, seed=0)
                method = "min-conflicts"
            if r["status"] == "solved":
                self.events_log.append(f"    CSP {'re-schedule' if s_now or banned else 'schedule'} of {len(pids)} parcels: solved by {method}")
                return {p: tuple(r["assign"][k]) for k, p in enumerate(pids)}
        # the strict CSP has no solution (remaining slots are too few for all windows and travel rules):
        # greedy fallback = capable vehicle that is closest to the parcel and not overloaded, earliest allowed slot
        self.events_log.append(f"    CSP {'re-schedule' if s_now or banned else 'schedule'} of {len(pids)} parcels: "
                               f"no solution in time, greedy fallback")
        self.fallbacks += 1
        out, load = {}, {v.id: 0 for v in self.vehs}
        for p in sorted(pids, key=lambda p: inst.parcels[p]["latest"]):
            cls = inst.parcels[p]["cls"]
            cell = tuple(inst.parcels[p]["loc"])
            cand = [v for v in self.vehs if v.active and v.id not in banned and cls in inst.caps[v.id]]
            v = min(cand, key=lambda v: self.planner.cost(v.pos, cell) + 6.0 * load[v.id])
            load[v.id] += 1
            out[p] = (v.id, max(s_now, inst.parcels[p]["earliest"]))
        return out

    # ---------------- execution world
    def ok(self, r, c):
        return self.world.passable(r, c) and (r, c) not in self.blocked

    def exec_step(self, pos, action):
        w, d = self.world, self.day
        if action == "T":
            return w.tunnel_map[pos], float(w.tunnel_cost), False
        act, slipped = action, False
        if self.rng.random() < d.slip[pos]:
            act, slipped = PERP[action][int(self.rng.integers(0, 2))], True
        dr, dc = MOVES[act]
        nr, nc = pos[0] + dr, pos[1] + dc
        if self.ok(nr, nc):
            cur, cost = (nr, nc), float(self.planner.base_cost[nr, nc] * d.mult[nr, nc])
        else:
            cur, cost = pos, 1.0
        pushed = False
        if self.rng.random() < w.wind_p:
            wr, wc = MOVES[w.wind_dir]
            if self.ok(cur[0] + wr, cur[1] + wc):
                cur = (cur[0] + wr, cur[1] + wc)
                cost += float(self.planner.base_cost[cur] * d.mult[cur])
                pushed = True
        return cur, cost, slipped or pushed

    def togo_map(self, target):
        key = (id(self.planner.w), target, tuple(sorted(self.blocked)))
        if key not in self.togo:
            self.togo[key] = dist_to_target(self.planner.w, target)
        return self.togo[key]

    def neighbors(self, pos):
        out = []
        for a, (dr, dc) in MOVES.items():
            n = (pos[0] + dr, pos[1] + dc)
            if self.ok(*n):
                out.append((a, n))
        if pos in self.world.tunnel_map:
            out.append(("T", self.world.tunnel_map[pos]))
        return out

    def evade(self, v, target, planned_next):
        """2-ply look-ahead: our move, then the rival's best reply (it may also stay). Used only when it is close."""
        rv, togo = self.rival, self.togo_map(target)
        r_moves = [rv] + [n for _, n in self.neighbors(rv) if _ != "T"]
        best, best_val = None, -1e18
        for a, n in self.neighbors(v.pos):
            if n == rv:
                continue
            worst = 1e18
            for r2 in r_moves:
                if r2 == n:
                    val = -1e4
                else:
                    val = -(float(self.planner.w.cost_map[n]) + float(togo[n])) \
                          + 3.0 * min(abs(n[0] - r2[0]) + abs(n[1] - r2[1]), 6)
                worst = min(worst, val)
            if worst > best_val or (worst == best_val and n == planned_next):
                best, best_val = (a, n), worst
        return best

    def rival_move(self, steps, target_pos):
        if steps <= 0:
            return
        hop = {target_pos: 0}                  # BFS from the target gives hop distances; the rival steps closer
        q = deque([target_pos])
        while q:
            x = q.popleft()
            for _a, n in self.neighbors(x):
                if n not in hop:
                    hop[n] = hop[x] + 1
                    q.append(n)
        for _ in range(steps):
            opts = [n for a, n in self.neighbors(self.rival) if a != "T"]
            opts = [n for n in opts if n in hop]
            if not opts:
                return
            m = min(hop[n] for n in opts)
            cand = [n for n in opts if hop[n] == m]
            self.rival = cand[int(self.rng.integers(len(cand)))]

    def check_intercept(self, v):
        if self.rival == v.pos:
            self.interceptions += 1
            v.clock += INTERCEPT_DELAY
            v.path = []
            far = [p for p in self.safe_cells if abs(p[0] - v.pos[0]) + abs(p[1] - v.pos[1]) >= 10]
            self.rival = far[int(self.rng.integers(len(far)))] if far else self.rival
            return True
        return False

    # ---------------- one vehicle event
    def deliver(self, v, stop):
        inst = self.inst
        for p in stop["pids"]:
            q = inst.parcels[p]
            t = max(v.clock, q["earliest"] * SLOT)
            while True:
                s = int(t // SLOT)
                if q["cls"] == "fragile" and inst.wind_rule and s in inst.windy:
                    t = (s + 1) * SLOT
                    continue
                if v.load.get(s, 0) >= CAP:
                    t = (s + 1) * SLOT
                    continue
                break
            self.wait_cost += max(0.0, t - v.clock)
            v.clock = t
            v.load[s] = v.load.get(s, 0) + 1
            self.parcel_res[p] = (s, s <= q["latest"])
            v.done += 1

    def step(self, v):
        stop = v.stops[0]
        if v.pos == stop["cell"]:
            self.deliver(v, stop)
            v.stops.pop(0)
            v.path = []
            return
        if stop["min_slot"] and v.clock < stop["min_slot"] * SLOT:
            v.clock = stop["min_slot"] * SLOT                     # wait for the slot of this trip
            return
        if not v.path:
            if not np.isfinite(self.planner.cost(v.pos, stop["cell"])):
                for p in stop["pids"]:
                    self.parcel_res[p] = (None, False)
                v.stops.pop(0)
                return
            v.path = self.planner._leg(v.pos, stop["cell"])[1:]
        nxt = v.path[0]
        a = "T" if abs(nxt[0] - v.pos[0]) + abs(nxt[1] - v.pos[1]) != 1 else \
            next(k for k, (dr, dc) in MOVES.items() if (v.pos[0] + dr, v.pos[1] + dc) == nxt)
        close = abs(self.rival[0] - v.pos[0]) + abs(self.rival[1] - v.pos[1]) <= EVADE_RANGE
        if close:
            ch = self.evade(v, stop["cell"], nxt)
            if ch is not None:
                a, nxt = ch
        new, c, deviated = self.exec_step(v.pos, a)
        v.pos, v.clock, v.cost = new, v.clock + c, v.cost + c
        if deviated or (close and new != v.path[0]):
            v.path = []
            v.replans += 1
        elif v.path and new == v.path[0]:
            v.path.pop(0)
        else:
            v.path = []
        speed = 1.0 if v.clock < self.swarm_until else RIVAL_SPEED
        mv = int(self.rng.random() < speed)          # as in the OEL game: one rival move per vehicle move, with probability = speed
        tgt = min((u for u in self.vehs if u.active), key=lambda u: abs(u.pos[0] - self.rival[0]) + abs(u.pos[1] - self.rival[1]))
        self.rival_move(mv, tgt.pos)
        for u in self.vehs:
            if u.active and self.check_intercept(u):
                break

    # ---------------- disruptions
    def fire(self, ev, gslot):
        kind, target = ev["type"], ev["target"]
        self.events_log.append(f"[{self.cfg}] day {self.day.index}: slot {ev['slot']} {kind} (target {target})")
        if kind == "rival_swarm":
            self.swarm_until = (ev["slot"] + 1) * SLOT
            tgt = min((u for u in self.vehs if u.active), key=lambda u: abs(u.pos[0] - self.rival[0]) + abs(u.pos[1] - self.rival[1]))
            self.rival_move(int(target), tgt.pos)
            return
        banned = set()
        if kind == "road_closure":
            legs = [(v, self.planner._leg(v.pos, v.stops[0]["cell"])) for v in self.vehs
                    if v.active and v.stops and np.isfinite(self.planner.cost(v.pos, v.stops[0]["cell"]))]
            if legs:
                busy, leg = max(legs, key=lambda t: len(t[1]))          # the vehicle with the longest road ahead
                keep = {busy.pos, *(tuple(self.inst.parcels[p]["loc"]) for p in self.remaining())}
                a0 = min(2 + 5 * target, max(1, len(leg) - 6))          # road segment number `target`, 5 cells long
                cells = [c for c in leg[a0:a0 + 5] if c not in keep]
                self.blocked |= set(cells)
                for pl in (self.plain, self.risky):
                    pl.set_blocked(self.blocked)
                self.events_log.append(f"    road closed: {len(cells)} cells")
        elif kind == "vehicle_breakdown":
            self.vehs[target].active = False
            self.vehs[target].stops = []
            banned = {target}
            self.events_log.append(f"    vehicle {target} out of service")
        pids = self.remaining()
        for v in self.vehs:
            v.stops, v.path = ([] if not v.active else v.stops), []
        if kind == "road_closure" and self.cfg == "C0":
            # C0 has no scheduler: keep every vehicle's parcels and only re-plan the order of its stops
            assign = {}
            for v in self.vehs:
                for st in v.stops:
                    for p in st["pids"]:
                        assign[p] = (v.id, None)
            for v in self.vehs:
                left = [p for p in pids if assign.get(p, (None,))[0] == v.id]
                v.stops = self.order_stops(v, left, 0) if left else []
            return
        assign = self.schedule(pids, min(gslot, H - 1), banned)
        self.build_work(assign, pids)

    # ---------------- the day
    def run(self):
        inst = self.inst
        comp = sorted(start_component(self.world))
        self.safe_cells = comp
        pids = list(range(inst.n))
        self.assign0 = self.schedule(pids, 0, set())
        self.build_work(self.assign0, pids)
        events = sorted(EXT["disruptions"], key=lambda e: e["slot"])
        n_ev = 0
        while n_ev < MAX_EVENTS:
            n_ev += 1
            act = [v for v in self.vehs if v.active and v.stops]
            if not act:
                break
            v = min(act, key=lambda u: u.clock)
            gt = v.clock
            for k, ev in enumerate(events):
                if k not in self.fired and gt >= ev["slot"] * SLOT:
                    self.fired.add(k)
                    self.fire(ev, int(gt // SLOT))
            act = [u for u in self.vehs if u.active and u.stops]
            if not act:
                break
            v = min(act, key=lambda u: u.clock)
            self.step(v)
        for p in range(inst.n):
            self.parcel_res.setdefault(p, (None, False))
        ot = sum(1 for p in range(inst.n) if self.parcel_res[p][1])
        return {"on_time": ot / inst.n, "cost": sum(v.cost for v in self.vehs), "interceptions": self.interceptions,
                "delivered": sum(1 for p in range(inst.n) if self.parcel_res[p][0] is not None) / inst.n,
                "replans": sum(v.replans for v in self.vehs), "schedules": self.sched_calls, "fallbacks": self.fallbacks,
                "events": n_ev}


def run_day(day, cfg, plain, risky, model, log=None):
    plain.set_blocked([])
    risky.set_blocked([])
    risky.clear_risk()
    return Tower(day, cfg, plain, risky, model, log).run()


# ================================================================ statistics
def t_ci(xs):
    xs = np.asarray(xs, dtype=float)
    n = len(xs)
    if n < 2:
        return float(xs.mean()), 0.0
    from scipy import stats
    return float(xs.mean()), float(stats.t.ppf(0.975, n - 1) * xs.std(ddof=1) / math.sqrt(n))


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out(config.STAMP)
    out("TASK 4: INTEGRATED SYSTEM, C0 / C1 / C2 OVER SIMULATED DAYS")
    out(f"{N_DAYS} days | {EXT['parcels_per_day']} parcels per day | fleet {EXT['fleet_size']} | slots {H} | "
        f"rival: interceptor, speed {RIVAL_SPEED} | lambda {risk.LAM}")
    out("disruptions: " + "; ".join(f"slot {e['slot']} {e['type']} (target {e['target']})" for e in EXT["disruptions"]))
    model = risk.load_model()
    plain = Planner()
    risky = Planner(plain.base)
    rows, evlog, t0 = [], [], time.perf_counter()
    for d in range(N_DAYS):
        day = make_day(plain, d)
        for cfg in CONFIGS:
            r = run_day(day, cfg, plain, risky, model, evlog if d == 0 else None)
            rows.append((d, cfg, day.weather, day.rush, r))
        print(f"  day {d:>2} (rain {day.weather}, rush {day.rush}): " + " | ".join(
            f"{c} on-time {rows[-3 + i][4]['on_time']:.2f} cost {rows[-3 + i][4]['cost']:.0f} "
            f"int {rows[-3 + i][4]['interceptions']}" for i, c in enumerate(CONFIGS)), flush=True)
    out(f"simulation took {time.perf_counter() - t0:.0f}s")
    out("")
    out("EVENTS ON DAY 0")
    for ln in evlog:
        out("  " + ln)

    out("")
    out(f"RESULTS: mean and 95% confidence interval (t distribution) over {N_DAYS} days")
    out(f"  {'configuration':<28}{'on-time rate':>22}{'total route cost':>24}{'rival interceptions':>26}")
    summary = {}
    for cfg in CONFIGS:
        xs = [r for (_, c, _, _, r) in rows if c == cfg]
        m = {k: t_ci([x[k] for x in xs]) for k in ("on_time", "cost", "interceptions", "delivered", "replans")}
        summary[cfg] = m
        out(f"  {CONFIG_NAMES[cfg]:<28}{m['on_time'][0]:>13.3f} +- {m['on_time'][1]:.3f}"
            f"{m['cost'][0]:>15.1f} +- {m['cost'][1]:.1f}{m['interceptions'][0]:>17.2f} +- {m['interceptions'][1]:.2f}")
    out("")
    out("PAIRED DIFFERENCES (same day, same parcels and conditions; mean and 95% CI; CI excluding 0 = significant)")
    for a, b in (("C0", "C1"), ("C1", "C2"), ("C0", "C2")):
        parts = []
        for k, lab in (("on_time", "on-time"), ("cost", "cost"), ("interceptions", "interceptions")):
            diff = [rb[k] - ra[k] for (_, ca, _, _, ra), (_, cb, _, _, rb) in zip(
                [r for r in rows if r[1] == a], [r for r in rows if r[1] == b])]
            m, h = t_ci(diff)
            parts.append(f"{lab} {m:+.3f} +- {h:.3f}{'*' if abs(m) > h else ''}")
        out(f"  {b} - {a}: " + " | ".join(parts))
    out(f"  parcels delivered at all: " + ", ".join(f"{c} {summary[c]['delivered'][0]:.3f}" for c in CONFIGS)
        + f" | replans per day: " + ", ".join(f"{c} {summary[c]['replans'][0]:.0f}" for c in CONFIGS))
    out(config.STAMP)

    with open(os.path.join(OUT, "task4_days.csv"), "w", newline="") as f:
        f.write("# " + config.STAMP + "\n")
        wr = csv.writer(f)
        wr.writerow(["day", "config", "rain", "rush", "on_time", "delivered", "route_cost", "interceptions", "replans"])
        for d, c, w, ru, r in rows:
            wr.writerow([d, c, w, ru, f"{r['on_time']:.4f}", f"{r['delivered']:.4f}", f"{r['cost']:.1f}",
                         r["interceptions"], r["replans"]])
    fig, axs = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (k, lab) in zip(axs, (("on_time", "on-time rate"), ("cost", "total route cost"),
                                  ("interceptions", "rival interceptions per day"))):
        ms = [summary[c][k][0] for c in CONFIGS]
        hs = [summary[c][k][1] for c in CONFIGS]
        ax.bar(range(3), ms, yerr=hs, capsize=4, color=["#8da0cb", "#66c2a5", "#fc8d62"])
        ax.set_xticks(range(3))
        ax.set_xticklabels(CONFIGS)
        ax.set_title(lab, fontsize=10)
    fig.suptitle(f"Task 4: configurations over {N_DAYS} days (mean, 95% CI)")
    fig.text(0.5, 0.005, config.STAMP, ha="center", fontsize=7)
    fig.savefig(os.path.join(OUT, "task4_configs.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    out("")
    out("files written to results/: task4_report.txt, task4_days.csv, task4_configs.png")
    out(config.STAMP)
    with open(os.path.join(OUT, "task4_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
