"""risk.py - Task 3: delivery-risk Bayesian network.

Pipeline
  1. A trip simulator (built on the OEL World: slips, wind, tunnels) generates N_SIM delivery runs under random
     conditions. Each run is one row: weather, rush_hour, the two extra causes of this instance, congestion, delay.
  2. Every conditional probability table (CPT) is estimated by COUNTING over those rows (Laplace smoothing alpha=1).
  3. Exact inference with pgmpy (variable elimination), >= 3 queries, one of them explaining away.
  4. Rejection sampling written from scratch, compared with the exact answers at 1,000 and 100,000 samples.
  5. Risk-aware costs for the planner: cost * (1 + lambda * P(delay)), and one route that changes because of it.

Run:  python risk.py      (writes everything into the results/ folder)
Other modules:  from risk import load_model;  model = load_model();  model.prob("delay", {"weather": 1})
"""
import copy
import itertools
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

import config
from oel_instance import make_project_extension
from planner import Planner
from heuristics import dist_to_target

try:
    from pgmpy.models import DiscreteBayesianNetwork as _BN
except ImportError:                      # older pgmpy
    from pgmpy.models import BayesianNetwork as _BN
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

OUT = "results"
N_SIM = 5000            # simulator runs (spec: at least 2,000)
ALPHA = 1.0             # Laplace smoothing for counting
REPEATS = 20            # repeats used to measure the average error of rejection sampling

# ---------------------------------------------------------------- instance-specific settings
EXT = make_project_extension(config.CMS_IDS)
EXTRAS = list(EXT["bn_extra_causes"])      # the two extra risk causes of this group
LAM = float(EXT["risk_lambda"])            # lambda of this group

# ---------------------------------------------------------------- simulator mechanism (our own modelling choices)
# Each cause: prior probability that it is active, noisy-OR strength towards congestion, extra slip probability,
# extra cost multiplier on every step. Values are chosen from everyday reasoning (see report, "Model justification").
P_RAIN, P_RUSH = 0.30, 0.35
BASE_CONG, CONG_RUSH, CONG_RAIN = 0.08, 0.35, 0.15
RAIN_SLIP_MULT = 1.6          # rain makes the vehicle slip 60% more often
COST_CONGESTION = 0.45        # congested roads cost 45% more per step
EFFECTS = {
    "roadworks":         dict(prior=0.15, cong=0.30, slip=0.00, cost=0.20),
    "sensor_outage":     dict(prior=0.10, cong=0.00, slip=0.12, cost=0.00),
    "driver_fatigue":    dict(prior=0.20, cong=0.00, slip=0.08, cost=0.05),
    "vehicle_condition": dict(prior=0.10, cong=0.00, slip=0.05, cost=0.15),
    "public_event":      dict(prior=0.10, cong=0.35, slip=0.00, cost=0.05),
}
QUANTILE = 0.90               # a delivery is "late" if it is slower than 90% of benign-condition trips
MAX_STEPS = 400

# ---------------------------------------------------------------- network structure
NODES = ["weather", "rush_hour"] + EXTRAS + ["congestion", "delay"]
PARENTS = {"weather": [], "rush_hour": []}
for _e in EXTRAS:
    PARENTS[_e] = []
PARENTS["congestion"] = ["weather", "rush_hour"] + [e for e in EXTRAS if EFFECTS[e]["cong"] > 0]
PARENTS["delay"] = ["weather", "congestion"] + [e for e in EXTRAS if EFFECTS[e]["slip"] > 0 or EFFECTS[e]["cost"] > 0]

LEGEND = "state 1 means: weather=rain, rush_hour=rush hour, congestion=congested, delay=late, extra causes=active"


# ================================================================ trip simulator
class TripSimulator:
    def __init__(self, planner):
        self.world = planner.w
        self.stops = list(self.world.stops)
        self.dist = [dist_to_target(self.world, s) for s in self.stops]
        self.origins = []
        for d in self.dist:
            cells = [(int(r), int(c)) for r, c in np.argwhere(np.isfinite(d)) if 6 <= d[r, c] <= 60]
            self.origins.append(cells)
        if not all(self.origins):
            raise RuntimeError("no usable trip origins for some stop")

    # --- conditions -> physical effects
    @staticmethod
    def p_congestion(ctx):
        q = 1.0 - BASE_CONG
        if ctx["rush_hour"]:
            q *= 1.0 - CONG_RUSH
        if ctx["weather"]:
            q *= 1.0 - CONG_RAIN
        for e in EXTRAS:
            if ctx[e]:
                q *= 1.0 - EFFECTS[e]["cong"]
        return 1.0 - q

    def make_context(self, rng):
        ctx = {"weather": int(rng.random() < P_RAIN), "rush_hour": int(rng.random() < P_RUSH)}
        for e in EXTRAS:
            ctx[e] = int(rng.random() < EFFECTS[e]["prior"])
        ctx["congestion"] = int(rng.random() < self.p_congestion(ctx))
        return ctx

    def trip(self, origin, goal_idx, ctx, rng):
        """One delivery from origin to stop goal_idx. Returns (planned_cost, actual_cost)."""
        slip = self.world.slip_p * (RAIN_SLIP_MULT if ctx["weather"] else 1.0)
        mult = 1.0 + COST_CONGESTION * ctx["congestion"]
        for e in EXTRAS:
            if ctx[e]:
                slip += EFFECTS[e]["slip"]
                mult += EFFECTS[e]["cost"]
        w = copy.copy(self.world)
        w.slip_p = min(slip, 0.9)
        dist, goal = self.dist[goal_idx], self.stops[goal_idx]
        pos, total, steps = origin, 0.0, 0
        planned = float(dist[origin])
        while pos != goal and steps < MAX_STEPS:
            best = min(w.neighbors(pos), key=lambda t: t[2] + dist[t[1]])
            pos, c, _ = w.stochastic_step(pos, best[0], rng)
            total += c * mult
            steps += 1
        if pos != goal:
            total = planned * 10.0
        return planned, total

    def calibrate(self, rng, n=500):
        """Late threshold = 90th percentile of actual/planned under benign conditions (clear, no rush, nothing active)."""
        ctx = {"weather": 0, "rush_hour": 0, "congestion": 0}
        ctx.update({e: 0 for e in EXTRAS})
        ratios = []
        for _ in range(n):
            g = int(rng.integers(len(self.stops)))
            o = self.origins[g][int(rng.integers(len(self.origins[g])))]
            planned, actual = self.trip(o, g, ctx, rng)
            ratios.append(actual / planned)
        return float(np.quantile(ratios, QUANTILE))

    def dataset(self, n, threshold, rng):
        data = {v: np.zeros(n, dtype=int) for v in NODES}
        for i in range(n):
            ctx = self.make_context(rng)
            g = int(rng.integers(len(self.stops)))
            o = self.origins[g][int(rng.integers(len(self.origins[g])))]
            planned, actual = self.trip(o, g, ctx, rng)
            for v in NODES[:-1]:
                data[v][i] = ctx[v]
            data["delay"][i] = int(actual > threshold * planned)
        return data


# ================================================================ learning CPTs by counting
def learn_cpts(data, alpha=ALPHA):
    cpts = {}
    for node in NODES:
        ps = PARENTS[node]
        shape = (2,) * len(ps)
        p1 = np.zeros(shape)
        cnt = np.zeros(shape, dtype=int)
        for combo in itertools.product((0, 1), repeat=len(ps)):
            mask = np.ones(len(data[node]), dtype=bool)
            for p, v in zip(ps, combo):
                mask &= data[p] == v
            n_c = int(mask.sum())
            k = int(data[node][mask].sum())
            p1[combo] = (k + alpha) / (n_c + 2 * alpha)
            cnt[combo] = n_c
        cpts[node] = {"parents": ps, "p1": p1, "n": cnt}
    return cpts


def cpt_text(cpts):
    lines = [LEGEND, ""]
    for node in NODES:
        ps, p1, cnt = cpts[node]["parents"], cpts[node]["p1"], cpts[node]["n"]
        if not ps:
            lines.append(f"P({node}=1) = {float(p1):.4f}   (n={int(cnt)})")
        else:
            lines.append(f"P({node}=1 | {', '.join(ps)})")
            lines.append("  " + "  ".join(f"{p:>14}" for p in ps) + "      n    P(1)")
            for combo in itertools.product((0, 1), repeat=len(ps)):
                lines.append("  " + "  ".join(f"{v:>14}" for v in combo) + f"  {int(cnt[combo]):>5}  {p1[combo]:.4f}")
        lines.append("")
    return lines


# ================================================================ exact inference (pgmpy)
def build_model(cpts):
    edges = [(p, node) for node in NODES for p in cpts[node]["parents"]]
    model = _BN(edges)
    for node in NODES:
        ps = cpts[node]["parents"]
        row1 = np.asarray(cpts[node]["p1"]).reshape(-1)
        values = np.vstack([1.0 - row1, row1])
        names = {node: [0, 1]}
        names.update({p: [0, 1] for p in ps})
        if ps:
            cpd = TabularCPD(node, 2, values, evidence=ps, evidence_card=[2] * len(ps), state_names=names)
        else:
            cpd = TabularCPD(node, 2, values, state_names=names)
        model.add_cpds(cpd)
    model.check_model()
    return model


class RiskModel:
    """Exact inference wrapper: model.prob(target, evidence) = P(target = 1 | evidence)."""

    def __init__(self, cpts):
        self.cpts = cpts
        self.model = build_model(cpts)
        self.ve = VariableElimination(self.model)
        self.cache = {}

    def prob(self, target, evidence=None):
        evidence = dict(evidence or {})
        key = (target, tuple(sorted(evidence.items())))
        if key not in self.cache:
            phi = self.ve.query(variables=[target], evidence=evidence or None, show_progress=False)
            self.cache[key] = float(phi.values[1])
        return self.cache[key]


def brute_force_prob(cpts, target, evidence):
    """Independent check of pgmpy: sum the full joint distribution over all 2^n assignments (n = 6 nodes)."""
    num = den = 0.0
    for combo in itertools.product((0, 1), repeat=len(NODES)):
        a = dict(zip(NODES, combo))
        if any(a[k] != v for k, v in evidence.items()):
            continue
        pj = 1.0
        for node in NODES:
            ps = cpts[node]["parents"]
            p1 = np.asarray(cpts[node]["p1"])
            q = float(p1[tuple(a[x] for x in ps)]) if ps else float(p1)
            pj *= q if a[node] == 1 else 1.0 - q
        den += pj
        if a[target] == 1:
            num += pj
    return num / den


# ================================================================ rejection sampling (written from scratch)
def forward_sample(cpts, n, rng):
    s = {}
    for node in NODES:                       # NODES is in topological order
        ps = cpts[node]["parents"]
        p1 = np.asarray(cpts[node]["p1"])
        p = p1[tuple(s[q] for q in ps)] if ps else p1
        s[node] = (rng.random(n) < p).astype(int)
    return s


def rejection_sampling(cpts, target, evidence, n, rng):
    """Draw n forward samples, keep those that agree with the evidence, return (P(target=1), accepted)."""
    s = forward_sample(cpts, n, rng)
    mask = np.ones(n, dtype=bool)
    for v, val in evidence.items():
        mask &= s[v] == val
    acc = int(mask.sum())
    est = float(s[target][mask].mean()) if acc else float("nan")
    return est, acc


def fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


# ================================================================ risk-aware costs
def make_zones(planner, base_path, rng, frac=1 / 3, radius=1, span=3):
    """Where each extra cause is active in the current situation (cells). One zone sits on the baseline route
    (centred at fraction `frac` of the route, `radius` cells around three consecutive route cells)."""
    w = planner.w
    keep = {tuple(w.start), *map(tuple, w.stops)}
    inner = [c for c in base_path if c not in keep]
    on_route = "roadworks" if "roadworks" in EXTRAS else EXTRAS[0]
    zones = {}
    m = min(max(0, int(len(inner) * frac)), max(0, len(inner) - span))
    blob = set()
    for (r, c) in inner[m:m + span]:
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if w.in_bounds(r + dr, c + dc):
                    blob.add((r + dr, c + dc))
    zones[on_route] = blob - keep
    other = [e for e in EXTRAS if e != on_route][0]
    for _ in range(100):
        r0, c0 = int(rng.integers(0, w.n - 5)), int(rng.integers(0, w.n - 5))
        rect = {(r, c) for r in range(r0, r0 + 5) for c in range(c0, c0 + 5)}
        if not (rect & blob):
            break
    zones[other] = rect - keep
    return zones


def build_risk_map(model, planner, weather, rush, zones, lam=LAM):
    """Returns (multiplier map, P(delay) map). multiplier = 1 + lambda * P(delay | situation of that cell)."""
    p_tab = {}
    for a in (0, 1):
        for b in (0, 1):
            ev = {"weather": weather, "rush_hour": rush, EXTRAS[0]: a, EXTRAS[1]: b}
            p_tab[(a, b)] = model.prob("delay", ev)
    n = planner.base.n
    mult, pmap = np.ones((n, n)), np.zeros((n, n))
    for r in range(n):
        for c in range(n):
            a = int((r, c) in zones[EXTRAS[0]])
            b = int((r, c) in zones[EXTRAS[1]])
            pmap[r, c] = p_tab[(a, b)]
            mult[r, c] = 1.0 + lam * p_tab[(a, b)]
    return mult, pmap, p_tab


def path_cost(planner, path, mult=None):
    total = 0.0
    for a, b in zip(path, path[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
            total += planner.base_cost[b] * (1.0 if mult is None else mult[b])
        else:
            total += planner.w.tunnel_cost
    return float(total)


# ================================================================ plots
def plot_graph(path):
    roots = ["weather", "rush_hour"] + EXTRAS
    pos = {v: (0.0, len(roots) - 1 - i) for i, v in enumerate(roots)}
    mid = (len(roots) - 1) / 2.0
    pos["congestion"] = (1.0, mid + 0.6)
    pos["delay"] = (2.0, mid)
    fig, ax = plt.subplots(figsize=(8, 5))
    for node in NODES:
        for p in PARENTS[node]:
            ax.annotate("", xy=pos[node], xytext=pos[p],
                        arrowprops=dict(arrowstyle="-|>", shrinkA=30, shrinkB=30, lw=1.2, color="#444444"))
    for v, (x, y) in pos.items():
        ax.text(x, y, v.replace("_", "\n"), ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.45", fc="#dbe9ff", ec="#2b5c9e"))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.7, len(roots) - 0.3)
    ax.axis("off")
    ax.set_title("Task 3: delivery-risk Bayesian network")
    fig.text(0.5, 0.01, config.STAMP, ha="center", fontsize=7)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _segments(path):
    segs = [[path[0]]]
    for a, b in zip(path, path[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
            segs[-1].append(b)
        else:
            segs.append([b])
    return segs


def plot_route(path_png, planner, r0, r1, zones):
    w = planner.w
    cmap = ListedColormap(["black", "#d9d9d9", "#b7e1a1", "#a0522d", "#7fb3e6"])
    fig, ax = plt.subplots(figsize=(8, 8.4))
    ax.imshow(planner.base_grid.astype(int) + 1, cmap=cmap, vmin=0, vmax=4)
    colors = {EXTRAS[0]: "#e41a1c", EXTRAS[1]: "#ff7f00"}
    for name, cells in zones.items():
        if cells:
            rr, cc = zip(*cells)
            ax.scatter(cc, rr, marker="s", s=55, facecolors="none", edgecolors=colors[name], label=f"{name} zone")
    for i, seg in enumerate(_segments(r0.path)):
        ax.plot([c for _, c in seg], [r for r, _ in seg], "--", color="#1f4fd8", lw=2.2,
                label="route without risk" if i == 0 else None)
    for i, seg in enumerate(_segments(r1.path)):
        ax.plot([c for _, c in seg], [r for r, _ in seg], "-", color="#c00000", lw=2.2,
                label="risk-aware route" if i == 0 else None)
    ax.scatter([w.start[1]], [w.start[0]], marker="*", s=220, c="gold", edgecolors="k", zorder=5, label="start")
    for i, (r, c) in enumerate(w.stops):
        ax.scatter([c], [r], marker="o", s=90, c="white", edgecolors="k", zorder=5)
        ax.annotate(str(i), (c, r), ha="center", va="center", fontsize=7, zorder=6)
    ax.set_title("Task 3: route with and without risk-aware costs")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7)
    fig.text(0.5, 0.005, config.STAMP, ha="center", fontsize=7)
    fig.savefig(path_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ================================================================ save / load (used by Task 4)
def save_cpts(cpts, threshold, path):
    blob = {"stamp": config.STAMP, "threshold": threshold, "lambda": LAM, "extras": EXTRAS, "nodes": NODES,
            "cpts": {n: {"parents": c["parents"], "p1": np.asarray(c["p1"]).tolist(),
                         "n": np.asarray(c["n"]).tolist()} for n, c in cpts.items()}}
    with open(path, "w") as f:
        json.dump(blob, f, indent=1)


def load_model(path=os.path.join(OUT, "task3_cpts.json")):
    with open(path) as f:
        blob = json.load(f)
    cpts = {n: {"parents": c["parents"], "p1": np.array(c["p1"]), "n": np.array(c["n"])}
            for n, c in blob["cpts"].items()}
    return RiskModel(cpts)


# ================================================================ main experiment
def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(config.seed_from_ids("|risk"))
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out(config.STAMP)
    out("TASK 3: DELIVERY RISK")
    out(f"extra causes: {EXTRAS} | lambda = {LAM} | simulator runs = {N_SIM}")
    out(f"graph edges: " + ", ".join(f"{p}->{n}" for n in NODES for p in PARENTS[n]))

    planner = Planner()
    sim = TripSimulator(planner)
    thr = sim.calibrate(rng)
    out(f"late threshold (90th percentile of actual/planned cost in benign conditions): {thr:.3f}")
    data = sim.dataset(N_SIM, thr, rng)
    out(f"simulated {N_SIM} deliveries: P(delay=1) = {data['delay'].mean():.3f}, "
        f"P(congestion=1) = {data['congestion'].mean():.3f}")
    with open(os.path.join(OUT, "task3_dataset.csv"), "w") as f:
        f.write("# " + config.STAMP + "\n")
        f.write(",".join(NODES) + "\n")
        for i in range(N_SIM):
            f.write(",".join(str(int(data[v][i])) for v in NODES) + "\n")

    # ---- CPTs
    cpts = learn_cpts(data)
    out("")
    out("PROBABILITY TABLES (estimated by counting, Laplace alpha = 1)")
    for ln in cpt_text(cpts):
        out(ln)
    out(config.STAMP)
    save_cpts(cpts, thr, os.path.join(OUT, "task3_cpts.json"))
    plot_graph(os.path.join(OUT, "task3_graph.png"))

    # ---- exact inference
    model = RiskModel(cpts)
    ea = next((e for e in EXTRAS if EFFECTS[e]["cong"] > 0), "weather")
    queries = [
        ("Q1 P(delay | rain, rush hour)", "delay", {"weather": 1, "rush_hour": 1}),
        ("Q2 P(delay | congestion)", "delay", {"congestion": 1}),
        (f"Q3a P({ea} | congestion)", ea, {"congestion": 1}),
        (f"Q3b P({ea} | congestion, rush hour)", ea, {"congestion": 1, "rush_hour": 1}),
        ("Q4 P(delay | rain, rush, " + ", ".join(EXTRAS) + ")", "delay",
         {"weather": 1, "rush_hour": 1, EXTRAS[0]: 1, EXTRAS[1]: 1}),
    ]
    out("")
    out("EXACT INFERENCE (pgmpy, variable elimination)")
    exact = {}
    for label, target, ev in queries:
        exact[label] = model.prob(target, ev)
        out(f"  {label:<55} = {exact[label]:.4f}")
    prior_ea = model.prob(ea)
    a, b = exact[queries[2][0]], exact[queries[3][0]]
    out(f"  explaining away: P({ea}) = {prior_ea:.4f} -> {a:.4f} after seeing congestion -> {b:.4f} "
        f"after also seeing rush hour ({'confirmed' if prior_ea < b < a else 'NOT confirmed'}: rush hour explains the "
        f"congestion, so {ea} becomes less likely)")
    diffs = [abs(exact[label] - brute_force_prob(cpts, target, ev)) for label, target, ev in queries]
    out(f"  self-check: pgmpy vs plain enumeration over the joint distribution, max |difference| = {max(diffs):.2e}")
    out(config.STAMP)

    # ---- rejection sampling vs exact
    out("")
    out(f"REJECTION SAMPLING vs EXACT (one run per size; MAE over {REPEATS} repeats)")
    head = f"  {'query':<55}{'exact':>8}{'RS1000':>9}{'acc':>6}{'RS100k':>9}{'acc':>7}{'MAE1k':>9}{'MAE100k':>9}"
    out(head)
    rows = []
    for label, target, ev in queries:
        ex = exact[label]
        e1, a1 = rejection_sampling(cpts, target, ev, 1000, rng)
        e2, a2 = rejection_sampling(cpts, target, ev, 100000, rng)
        maes = []
        for n in (1000, 100000):
            errs = []
            for _ in range(REPEATS):
                est, acc = rejection_sampling(cpts, target, ev, n, rng)
                if acc:
                    errs.append(abs(est - ex))
            maes.append(float(np.mean(errs)) if errs else float("nan"))
        rows.append((label, ex, e1, a1, e2, a2, maes[0], maes[1]))
        out(f"  {label:<55}{ex:>8.4f}{fmt(e1):>9}{a1:>6}{fmt(e2):>9}{a2:>7}{fmt(maes[0]):>9}{fmt(maes[1]):>9}")
    with open(os.path.join(OUT, "task3_sampling.csv"), "w") as f:
        f.write("# " + config.STAMP + "\n")
        f.write("query,exact,rs_1000,accepted_1000,rs_100000,accepted_100000,mae_1000,mae_100000\n")
        for r in rows:
            f.write(",".join([f'"{r[0]}"'] + [fmt(x, 6) if isinstance(x, float) else str(x) for x in r[1:]]) + "\n")
    out("  (n/a = no sample matched the evidence; rare evidence needs many more samples)")
    out(config.STAMP)

    # ---- risk-aware planning
    out("")
    out("RISK-AWARE PLANNING (rainy rush hour, extra causes active in zones)")
    planner.clear_risk()
    planner.set_blocked([])
    w = planner.w
    r0 = planner.plan(w.start, w.stops)

    # Try several placements of the on-route zone (where on the route, how wide) and keep the one where the
    # risk-aware route saves the most risk-weighted cost compared with keeping the plain route. This is an
    # illustrative scenario, not a claim that every placement changes the route: all placements are listed below.
    chosen, tried = None, []
    for radius, span in ((1, 3), (2, 3), (1, 6), (2, 6), (3, 6)):
        for frac in (0.25, 0.40, 0.55, 0.70):
            z = make_zones(planner, r0.path, np.random.default_rng(config.seed_from_ids("|zones")), frac, radius, span)
            m_, pm_, pt_ = build_risk_map(model, planner, 1, 1, z)
            planner.set_risk(m_)
            r_ = planner.plan(w.start, w.stops)
            planner.clear_risk()
            changed = r_.path != r0.path
            gain = path_cost(planner, r0.path, m_) - path_cost(planner, r_.path, m_)
            tried.append((radius, span, frac, changed, gain))
            if chosen is None or gain > chosen[-1] + 1e-9:
                chosen = (z, m_, pm_, pt_, r_, radius, span, frac, changed, gain)
    zones, mult, pmap, p_tab, r1, radius, span, frac, changed, gain = chosen
    out("  placements tried (radius, route cells, position, route changed, risk-weighted cost saved): "
        + "; ".join(f"({a}, {sp}, {b:.2f}, {'yes' if c else 'no'}, {g:.1f})" for a, sp, b, c, g in tried))
    out(f"  scenario used: on-route zone radius {radius} around {span} route cells at {frac:.0%} of the route, "
        f"route changed = {changed}, risk-weighted cost saved = {gain:.1f}")
    out("  P(delay | rain, rush, " + EXTRAS[0] + ", " + EXTRAS[1] + "):")
    for (x, y), p in p_tab.items():
        out(f"    {EXTRAS[0]}={x} {EXTRAS[1]}={y}: {p:.4f}  -> cost multiplier {1 + LAM * p:.3f}")
    planner.set_risk(mult)

    def zone_cells(path):
        return sum(1 for c in path[1:] if any(c in z for z in zones.values()))

    out(f"  {'route':<18}{'base cost':>10}{'risk-aware cost':>17}{'sum P(delay)':>14}{'cells in zones':>16}")
    for name, r in (("without risk", r0), ("risk-aware", r1)):
        out(f"  {name:<18}{path_cost(planner, r.path):>10.1f}{path_cost(planner, r.path, mult):>17.1f}"
            f"{sum(pmap[c] for c in r.path[1:]):>14.2f}{zone_cells(r.path):>16}")
    if r1.path != r0.path:
        b0, b1 = path_cost(planner, r0.path), path_cost(planner, r1.path)
        if b1 > b0 + 1e-9:
            out(f"  the route CHANGED: the risk-aware planner accepts a higher base cost ({b0:.1f} -> {b1:.1f}) "
                f"to stay out of the risky zones.")
        else:
            out(f"  the route CHANGED at the same base cost ({b0:.1f}): it simply avoids cells with higher P(delay).")
        out(f"  visit order without risk: {r0.order}")
        out(f"  visit order with risk   : {r1.order}")
    else:
        out("  the route did not change in this situation.")
    plot_route(os.path.join(OUT, "task3_route.png"), planner, r0, r1, zones)
    planner.clear_risk()

    out("")
    out("files written to results/: task3_report.txt, task3_cpts.json, task3_dataset.csv, task3_sampling.csv, "
        "task3_graph.png, task3_route.png")
    out(config.STAMP)
    with open(os.path.join(OUT, "task3_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
