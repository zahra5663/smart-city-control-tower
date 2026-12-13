"""csp.py - Task 2: fleet scheduling as a constraint satisfaction problem.

Variables : for every parcel, one (vehicle, time slot) pair.  Value index = vehicle * H + slot.
Constraints (see CONSTRAINT_TABLE):
  (a) the slot lies inside the parcel's time window
  (b) special parcels (fragile, hazmat, ...) only go to vehicles that can carry them
  (c) a vehicle carries at most `vehicle_capacity` parcels in one slot (one slot = one trip)
  (d) travel time: two parcels of the same vehicle need  cost(a, b) <= SLOT_TIME * |slot_a - slot_b| + SLACK,
      where cost() comes from the OEL planner (Dijkstra on your terrain costs, wind-free, tunnels included)
  (e) at most `charging_bays` different vehicles can use the depot in the same slot
  (f) twist rule (wind_drift): in high-wind slots fragile parcels are not delivered

Solvers (own code, no libraries): backtracking search with MRV + forward checking, and min-conflicts local search.

Run:  python csp.py     (writes results/task2_*.txt/csv)
Other modules:  from csp import build_instance, backtracking, min_conflicts, check_solution
"""
import csv
import hashlib
import itertools
import os
import time

import numpy as np

import config
from oel_instance import make_project_extension
from planner import Planner

OUT = "results"
SLOT_TIME = 40.0        # travel-cost units a vehicle can drive in one slot
SLACK = 12.0            # extra cost allowed for parcels in the same slot (a short hop inside one neighbourhood)
P_STANDARD, P_DEPOT = 0.60, 0.25
POOL_COST = 20.0        # hubs of one vehicle lie inside this travel-cost radius of its anchor cell
HUB_RADIUS = 6.0        # parcels of one trip (vehicle, slot) lie inside this radius of the trip hub (pairwise <= SLACK)
N_WINDY = 2             # number of high-wind slots (twist wind_drift)
MC_RUNS = 10            # repeats of the randomised min-conflicts search
BT_TIME_LIMIT = 30.0    # seconds, backtracking
BT_NODE_LIMIT = 3_000_000
MC_STEP_LIMIT = 60_000

EXT = make_project_extension(config.CMS_IDS)
TWISTS = list(config.load()[0]["twists"])

CONSTRAINT_TABLE = [
    ("a", "time window", "unary", "slot in [earliest_i, latest_i]", "window width = time_window_width_slots"),
    ("b", "special parcels", "unary", "class_i in capabilities[vehicle_i]", "fragile / hazmat: only capable vehicles"),
    ("c", "capacity", "global", "#{parcels of one vehicle in one slot} <= vehicle_capacity", "one slot = one trip"),
    ("d", "travel time", "binary", "same vehicle: cost(a,b) <= SLOT_TIME*|slot_a-slot_b| + SLACK",
     "cost() = OEL planner, tunnels included"),
    ("e", "depot", "global", "#{vehicles at the depot in a slot} <= charging_bays",
     "only parcels loaded at the depot count"),
    ("f", "wind drift (twist)", "unary", "fragile parcel => slot not in high-wind slots", "from twist wind_drift"),
]


# ================================================================ instances
class CSPInstance:
    def __init__(self, parcels, C, nv, H, cap, bays, caps, windy, planted=None, name=""):
        self.parcels, self.C, self.nv, self.H = parcels, C, nv, H
        self.cap, self.bays, self.caps, self.windy = cap, bays, caps, set(windy)
        self.planted, self.name = planted, name
        self.n = len(parcels)
        self.depot = np.array([p["depot"] for p in parcels], dtype=bool)
        self.dom = np.zeros((self.n, nv, H), dtype=bool)          # unary constraints (a), (b), (f)
        for i, p in enumerate(parcels):
            for v in range(nv):
                if p["cls"] not in caps[v]:
                    continue
                for s in range(p["earliest"], p["latest"] + 1):
                    if p["cls"] == "fragile" and s in self.windy and self.wind_rule:
                        continue
                    self.dom[i, v, s] = True

    wind_rule = "wind_drift" in TWISTS


def cost_matrix(planner, cells):
    """Symmetric travel-cost matrix between cells: max of both directions, from the OEL planner's cost()."""
    D = np.array([[planner.cost(a, b) for b in cells] for a in cells])
    return np.maximum(D, D.T)


def build_instance(planner, n_parcels, tag, name=""):
    """Random daily instance with a PLANTED feasible schedule, so a solution is guaranteed to exist."""
    rng = np.random.default_rng(config.seed_from_ids("|csp|" + tag))
    H, W = EXT["horizon_slots"], EXT["time_window_width_slots"]
    nv, cap, bays = EXT["fleet_size"], EXT["vehicle_capacity"], EXT["charging_bays"]
    caps = EXT["vehicle_capabilities"]
    classes = EXT["special_parcel_classes"]
    windy = sorted(int(x) for x in rng.choice(H, N_WINDY, replace=False))

    w = planner.w
    free = [tuple(map(int, c)) for c in np.argwhere(w.grid >= 0)]
    idx = {c: i for i, c in enumerate(free)}
    key = f"{w.inst['instance_id']}|" + hashlib.md5(np.nan_to_num(w.cost_map, posinf=-1.0).tobytes()).hexdigest()
    cache = os.path.join(OUT, "cost_matrix.npy")
    CM = None
    if os.path.exists(cache) and os.path.exists(cache + ".key") and open(cache + ".key").read() == key:
        CM = np.load(cache)
    if CM is None:
        CM = cost_matrix(planner, free)
        os.makedirs(OUT, exist_ok=True)
        np.save(cache, CM)
        open(cache + ".key", "w").write(key)

    anchors, pools = [], []
    for v in range(nv):
        while True:
            a = int(rng.integers(len(free)))
            pool = np.flatnonzero(CM[a] <= POOL_COST)
            if len(pool) >= 25:
                anchors.append(a)
                pools.append(pool)
                break
    depot_vehicles = {s: set(int(x) for x in rng.choice(nv, min(bays, nv), replace=False)) for s in range(H)}

    def ok_pair(c1, s1, c2, s2):
        return CM[c1, c2] <= SLOT_TIME * abs(s1 - s2) + SLACK

    planted, load, hubs, per_vehicle = [], {}, {}, {v: [] for v in range(nv)}
    parcels = []
    probs = [P_STANDARD] + [(1 - P_STANDARD) / len(classes)] * len(classes)
    tries = 0
    while len(parcels) < n_parcels:
        tries += 1
        if tries > 400_000:
            raise RuntimeError("could not plant a feasible schedule; lower the parcel count or SLACK/SLOT_TIME")
        v, s = int(rng.integers(nv)), int(rng.integers(H))
        if load.get((v, s), 0) >= cap:
            continue
        cls = (["standard"] + classes)[int(rng.choice(len(probs), p=probs))]
        if cls not in caps[v] or (cls == "fragile" and s in windy and TWISTS.count("wind_drift")):
            continue
        depot = bool(rng.random() < P_DEPOT)
        if depot and v not in depot_vehicles[s]:
            continue
        if (v, s) not in hubs:
            hubs[(v, s)] = int(pools[v][int(rng.integers(len(pools[v])))])
        near = np.flatnonzero(CM[hubs[(v, s)]] <= HUB_RADIUS)
        cell = int(near[int(rng.integers(len(near)))])
        if not all(ok_pair(cell, s, c2, s2) for c2, s2 in per_vehicle[v]):
            continue
        a_ = int(rng.integers(0, W))
        earliest = max(0, min(s - a_, H - W)) if H >= W else 0
        latest = min(H - 1, earliest + W - 1)
        if not (earliest <= s <= latest):
            earliest, latest = max(0, s - W + 1), s
        parcels.append({"id": len(parcels), "cell": cell, "loc": free[cell], "cls": cls, "earliest": earliest,
                        "latest": latest, "depot": depot})
        planted.append((v, s))
        per_vehicle[v].append((cell, s))
        load[(v, s)] = load.get((v, s), 0) + 1
    # local cost matrix between the parcels
    cells = np.array([p["cell"] for p in parcels])
    C = CM[np.ix_(cells, cells)]
    inst = CSPInstance(parcels, C, nv, H, cap, bays, caps, windy, planted, name or tag)
    inst.bases = [free[a] for a in anchors]          # where each vehicle starts the day (its home district)
    return inst


# ================================================================ independent checker
def check_solution(inst, assign):
    """assign[i] = (vehicle, slot). Returns {constraint letter: number of violations} (straightforward loops)."""
    viol = {k: 0 for k in "abcdef"}
    n = inst.n
    for i, (v, s) in enumerate(assign):
        p = inst.parcels[i]
        if not (p["earliest"] <= s <= p["latest"]):
            viol["a"] += 1
        if p["cls"] not in inst.caps[v]:
            viol["b"] += 1
        if inst.wind_rule and p["cls"] == "fragile" and s in inst.windy:
            viol["f"] += 1
    load = {}
    for v, s in assign:
        load[(v, s)] = load.get((v, s), 0) + 1
    viol["c"] = sum(max(0, k - inst.cap) for k in load.values())
    for i, j in itertools.combinations(range(n), 2):
        (vi, si), (vj, sj) = assign[i], assign[j]
        if vi == vj and inst.C[i, j] > SLOT_TIME * abs(si - sj) + SLACK:
            viol["d"] += 1
    at_depot = {}
    for i, (v, s) in enumerate(assign):
        if inst.parcels[i]["depot"]:
            at_depot.setdefault(s, set()).add(v)
    viol["e"] = sum(max(0, len(vs) - inst.bays) for vs in at_depot.values())
    return viol


# ================================================================ backtracking: MRV + forward checking
class Timeout(Exception):
    pass


def backtracking(inst, time_limit=BT_TIME_LIMIT, node_limit=BT_NODE_LIMIT):
    n, nv, H = inst.n, inst.nv, inst.H
    NV = nv * H
    pow2 = np.array([1 << j for j in range(NV)], dtype=np.int64)
    veh = np.arange(NV) // H
    slot = np.arange(NV) % H
    same_v = veh[:, None] == veh[None, :]
    slot_gap = np.abs(slot[:, None] - slot[None, :])

    dom = [int((inst.dom[i].reshape(-1).astype(np.int64) * pow2).sum()) for i in range(n)]
    cell_bit = [1 << j for j in range(NV)]
    slot_mask = [sum(1 << (v * H + s) for v in range(nv)) for s in range(H)]
    bad_cache = {}

    def bad(p, q, val):
        """Mask of q's values that conflict with parcel p taking value `val` (constraint d)."""
        key = (p, q)
        if key not in bad_cache:
            conflict = same_v & (inst.C[p, q] > SLOT_TIME * slot_gap + SLACK)       # [val_p, val_q]
            bad_cache[key] = [int((conflict[a].astype(np.int64) * pow2).sum()) for a in range(NV)]
        return bad_cache[key][val]

    assigned = [-1] * n
    cap_count = [0] * NV
    depot_cnt = [dict() for _ in range(H)]          # slot -> {vehicle: #depot parcels}
    stats = {"assignments": 0, "failed": 0}
    t0 = time.perf_counter()

    def select():
        best, bsz = -1, 10 ** 9
        for i in range(n):
            if assigned[i] < 0:
                sz = dom[i].bit_count()
                if sz < bsz:
                    best, bsz = i, sz
        return best

    def rec(left):
        if left == 0:
            return True
        x = select()
        d = dom[x]
        vals = [j for j in range(NV) if (d >> j) & 1]
        for val in vals:
            stats["assignments"] += 1
            if stats["assignments"] > node_limit or (stats["assignments"] & 255) == 0 and \
                    time.perf_counter() - t0 > time_limit:
                raise Timeout()
            v, s = divmod(val, H)
            if inst.depot[x] and v not in depot_cnt[s] and len(depot_cnt[s]) >= inst.bays:
                continue
            assigned[x] = val
            cap_count[val] += 1
            if inst.depot[x]:
                depot_cnt[s][v] = depot_cnt[s].get(v, 0) + 1
            trail, ok = [], True
            full_cell = cell_bit[val] if cap_count[val] >= inst.cap else 0
            lock = 0
            if inst.depot[x] and len(depot_cnt[s]) >= inst.bays:
                allowed = sum(cell_bit[vv * H + s] for vv in depot_cnt[s])
                lock = slot_mask[s] & ~allowed                         # other vehicles are locked out of the depot
            for q in range(n):
                if assigned[q] >= 0:
                    continue
                nd = dom[q] & ~bad(x, q, val) & ~full_cell
                if inst.depot[q]:
                    nd &= ~lock
                if nd != dom[q]:
                    trail.append((q, dom[q]))
                    dom[q] = nd
                    if nd == 0:
                        ok = False
                        break
            if ok and rec(left - 1):
                return True
            stats["failed"] += 1
            for q, old in trail:
                dom[q] = old
            if inst.depot[x]:
                depot_cnt[s][v] -= 1
                if depot_cnt[s][v] == 0:
                    del depot_cnt[s][v]
            cap_count[val] -= 1
            assigned[x] = -1
        return False

    status = "solved"
    try:
        found = rec(n) if all(d for d in dom) else False
        if not found:
            status = "no solution"
    except Timeout:
        status = "timeout"
    elapsed = time.perf_counter() - t0
    sol = [divmod(a, H) for a in assigned] if status == "solved" else None
    return {"status": status, "assign": sol, "assignments": stats["assignments"], "backtracks": stats["failed"],
            "time_s": elapsed}


# ================================================================ min-conflicts local search
def _conflicts_per_var(inst, V, S):
    n, nv, H = inst.n, inst.nv, inst.H
    same = V[:, None] == V[None, :]
    far = inst.C > SLOT_TIME * np.abs(S[:, None] - S[None, :]) + SLACK
    pair = same & far
    np.fill_diagonal(pair, False)
    conf = pair.sum(1)
    cell = V * H + S
    cnt = np.bincount(cell, minlength=nv * H)
    conf = conf + (cnt[cell] > inst.cap)
    for s in range(H):
        sel = np.flatnonzero(inst.depot & (S == s))
        if len(sel) and len(set(V[sel])) > inst.bays:
            conf[sel] += 1
    return conf


def _candidate_counts(inst, i, V, S):
    n, nv, H = inst.n, inst.nv, inst.H
    keep = np.ones(n, dtype=bool)
    keep[i] = False
    Vj, Sj, Cij = V[keep], S[keep], inst.C[i, keep]
    far = Cij[None, :] > SLOT_TIME * np.abs(np.arange(H)[:, None] - Sj[None, :]) + SLACK        # (H, m)
    onehot = (Vj[:, None] == np.arange(nv)[None, :]).astype(np.int64)                          # (m, nv)
    total = (far.astype(np.int64) @ onehot).T.astype(float)                                    # (nv, H)
    occ = np.bincount(Vj * H + Sj, minlength=nv * H).reshape(nv, H)
    total += np.maximum(0, occ - inst.cap + 1)
    if inst.depot[i]:
        dep = inst.depot[keep]
        cds = np.bincount(Sj[dep] * nv + Vj[dep], minlength=H * nv).reshape(H, nv)
        distinct = (cds > 0).sum(1)
        for s in range(H):
            for v in range(nv):
                own = cds[s, v]
                if distinct[s] + (own == 0) > inst.bays:
                    total[v, s] += cds[s].sum() - own
    total[~inst.dom[i]] = np.inf
    return total


def min_conflicts(inst, max_steps=MC_STEP_LIMIT, p_noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    n, nv, H = inst.n, inst.nv, inst.H
    V, S = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for i in range(n):
        vs = np.argwhere(inst.dom[i])
        if len(vs) == 0:
            return {"status": "no solution", "assign": None, "assignments": 0, "steps": 0, "time_s": 0.0}
        V[i], S[i] = vs[int(rng.integers(len(vs)))]
    assignments, steps, t0 = n, 0, time.perf_counter()
    status = "step limit"
    while steps < max_steps:
        conf = _conflicts_per_var(inst, V, S)
        bad = np.flatnonzero(conf)
        if len(bad) == 0:
            status = "solved"
            break
        i = int(bad[int(rng.integers(len(bad)))])
        cc = _candidate_counts(inst, i, V, S)
        if rng.random() < p_noise:
            choices = np.argwhere(np.isfinite(cc))
        else:
            choices = np.argwhere(cc == cc.min())
        V[i], S[i] = choices[int(rng.integers(len(choices)))]
        assignments += 1
        steps += 1
    elapsed = time.perf_counter() - t0
    sol = [(int(V[i]), int(S[i])) for i in range(n)] if status == "solved" else None
    return {"status": status, "assign": sol, "assignments": assignments, "steps": steps, "time_s": elapsed,
            "final_conflicts": int(_conflicts_per_var(inst, V, S).sum())}


# ================================================================ experiment
def main():
    os.makedirs(OUT, exist_ok=True)
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out(config.STAMP)
    out("TASK 2: FLEET SCHEDULING (CSP)")
    out(f"fleet {EXT['fleet_size']} | capacity {EXT['vehicle_capacity']} per slot | capabilities "
        f"{EXT['vehicle_capabilities']} | slots {EXT['horizon_slots']} | window width "
        f"{EXT['time_window_width_slots']} | charging bays {EXT['charging_bays']} | twists {TWISTS}")
    out(f"travel model: SLOT_TIME = {SLOT_TIME}, SLACK = {SLACK}")
    out("")
    out("CONSTRAINT TABLE")
    out(f"  {'id':<3}{'name':<20}{'type':<8}{'rule':<72}note")
    for cid, nm, ty, rule, note in CONSTRAINT_TABLE:
        out(f"  {cid:<3}{nm:<20}{ty:<8}{rule:<72}{note}")
    out(config.STAMP)

    planner = Planner()
    t = time.perf_counter()
    daily = build_instance(planner, EXT["parcels_per_day"], "daily", "daily")
    stress = build_instance(planner, EXT["stress_test_parcels"], "stress", "stress")
    out("")
    out(f"instances built in {time.perf_counter() - t:.1f}s: daily {daily.n} parcels, stress {stress.n} parcels "
        f"({EXT['fleet_size'] * EXT['horizon_slots']} vehicle-slots, capacity {EXT['vehicle_capacity']} each)")
    for inst in (daily, stress):
        sizes = inst.dom.reshape(inst.n, -1).sum(1)
        cls = {c: sum(p["cls"] == c for p in inst.parcels) for c in ["standard"] + EXT["special_parcel_classes"]}
        out(f"  {inst.name}: classes {cls}, depot parcels {int(inst.depot.sum())}, high-wind slots "
            f"{sorted(inst.windy)}, domain size min/mean/max = {sizes.min()}/{sizes.mean():.1f}/{sizes.max()}")

    rows = []
    out("")
    out("RESULTS (assignments tried = every time a variable is given a value)")
    out(f"  {'method':<46}{'instance':<9}{'status':<12}{'assignments':>13}{'time (s)':>10}{'violations':>12}")
    for inst in (daily, stress):
        r = backtracking(inst)
        viol = sum(check_solution(inst, r["assign"]).values()) if r["assign"] else None
        rows.append(("backtracking MRV+FC", inst.name, r["status"], r["assignments"], r["time_s"], viol))
        out(f"  {'backtracking MRV+FC':<46}{inst.name:<9}{r['status']:<12}{r['assignments']:>13}"
            f"{r['time_s']:>10.2f}{'-' if viol is None else viol:>12}")
        runs = [min_conflicts(inst, seed=sd) for sd in range(MC_RUNS)]
        okr = [x for x in runs if x["status"] == "solved"]
        viol = max((sum(check_solution(inst, x["assign"]).values()) for x in okr), default=None)
        a = np.mean([x["assignments"] for x in runs])
        tm = np.mean([x["time_s"] for x in runs])
        rows.append((f"min-conflicts ({len(okr)}/{MC_RUNS} solved)", inst.name, f"{len(okr)}/{MC_RUNS}", a, tm, viol))
        out(f"  {'min-conflicts (mean of ' + str(MC_RUNS) + ' runs)':<46}{inst.name:<9}"
            f"{str(len(okr)) + '/' + str(MC_RUNS):<12}{a:>13.0f}{tm:>10.2f}{'-' if viol is None else viol:>12}")
        if len(okr) < len(runs):
            out(f"    unsolved runs ended with {[x['final_conflicts'] for x in runs if x['status'] != 'solved']} "
                f"remaining conflicts after {MC_STEP_LIMIT} steps")
    out("  violations = total constraint violations found by the independent checker (0 = valid schedule)")
    out(config.STAMP)

    with open(os.path.join(OUT, "task2_results.csv"), "w", newline="") as f:
        f.write("# " + config.STAMP + "\n")
        wr = csv.writer(f)
        wr.writerow(["method", "instance", "status", "assignments", "time_s", "violations"])
        for r in rows:
            wr.writerow([r[0], r[1], r[2], f"{r[3]:.0f}", f"{r[4]:.3f}", r[5]])
    with open(os.path.join(OUT, "task2_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
