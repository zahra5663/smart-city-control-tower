"""dispatcher.py - Task 4: LLM dispatcher with four tools and an argument-checking layer.

Tools (the LLM calls exactly one per step, as in your OEL llm_agent.py):
  plan_route(first_stop, avoid_terrain, max_cost)  route over the three delivery stops (planner.py, A*)
  simulate(plan_id)                               drives the plan 20 times with slips and wind, reports the actual cost
  reschedule(vehicle_id, from_slot)               CSP re-schedule of the parcels after a vehicle breakdown
  query_risk(weather, rush_hour, ...)             P(delay | evidence) from the Bayesian network of Task 3

Two modes are compared on the same 10 plain-language requests:
  validate=False : arguments are used as the LLM gives them; impossible values are silently repaired or ignored
  validate=True  : every call is checked first; a bad call is NOT executed and the LLM gets an error message

Run:   set GEMINI_API_KEY=...   then   python dispatcher.py
       python dispatcher.py --mock        pipeline test without an API (numbers must NOT be used in the report)
       python dispatcher.py --only=3,5    rerun only some requests (keeps the other results)
       python dispatcher.py --summary     print the saved tables again
"""
import json
import os
import re
import sys

import numpy as np

import config
import risk
import system
from llm_agent import Gemini, parse_json
from oel_instance import TERRAINS
from planner import Planner
from task1_rival import wilson

OUT = "results"
MAX_STEPS = 8
N_SIM_RUNS = 20
EXT = system.EXT
BN_NODES = [n for n in risk.NODES if n != "delay"]          # evidence the Bayesian network accepts


# ================================================================ shared state (built once)
class _State:
    def __init__(self):
        self.plain = Planner()
        self.risky = Planner(self.plain.base)
        self.world = self.plain.base
        self.model = risk.load_model()
        day = system.make_day(self.plain, 0)
        self.tower = system.Tower(day, "C1", self.plain, self.risky, self.model, [])
        self.base_assign = self.tower.schedule(list(range(day.inst.n)), 0, set())


_STATE = None


def state():
    global _STATE
    if _STATE is None:
        _STATE = _State()
    return _STATE


# ================================================================ argument checking
def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def check_args(action, args, plans=None):
    """Returns a list of problems (empty = arguments are valid). Used by the validation layer and by the evaluation."""
    S = state()
    K, nv, H = len(S.world.stops), EXT["fleet_size"], EXT["horizon_slots"]
    if not isinstance(args, dict):
        return ["args must be a JSON object"]
    errs = []
    if action == "plan_route":
        allowed = {"first_stop", "avoid_terrain", "max_cost"}
        errs += [f"unknown argument '{k}' (allowed: {sorted(allowed)})" for k in args if k not in allowed]
        fs = args.get("first_stop")
        if fs is not None and not (_is_int(fs) and 1 <= fs <= K):
            errs.append(f"first_stop must be an integer from 1 to {K}, got {fs!r}")
        av = args.get("avoid_terrain")
        if av is not None:
            if not isinstance(av, list) or not all(isinstance(t, str) for t in av):
                errs.append("avoid_terrain must be a list of terrain names")
            else:
                errs += [f"unknown terrain '{t}' (allowed: {TERRAINS})" for t in av if t not in TERRAINS]
        mc = args.get("max_cost")
        if mc is not None and not (_is_num(mc) and mc > 0):
            errs.append(f"max_cost must be a positive number, got {mc!r}")
    elif action == "simulate":
        errs += [f"unknown argument '{k}' (allowed: ['plan_id'])" for k in args if k != "plan_id"]
        pid = args.get("plan_id")
        if not _is_int(pid) or (plans is not None and pid not in plans):
            errs.append(f"plan_id {pid!r} does not exist; call plan_route first and use the plan_id it returns")
    elif action == "reschedule":
        errs += [f"unknown argument '{k}' (allowed: ['vehicle_id', 'from_slot'])" for k in args
                 if k not in ("vehicle_id", "from_slot")]
        v, s = args.get("vehicle_id"), args.get("from_slot")
        if not (_is_int(v) and 0 <= v < nv):
            errs.append(f"vehicle_id must be an integer from 0 to {nv - 1}, got {v!r}")
        if not (_is_int(s) and 0 <= s < H):
            errs.append(f"from_slot must be an integer from 0 to {H - 1}, got {s!r}")
    elif action == "query_risk":
        for k, v in args.items():
            if k not in BN_NODES:
                errs.append(f"unknown risk factor '{k}' (allowed: {BN_NODES})")
            elif not (v in (0, 1) and (_is_int(v) or isinstance(v, bool))):
                errs.append(f"{k} must be 0 or 1, got {v!r}")
    else:
        errs.append(f"unknown tool '{action}' (tools: plan_route, simulate, reschedule, query_risk)")
    return errs


# ================================================================ the four tools
class Dispatcher:
    def __init__(self, validate=True, seed=0):
        self.validate, self.seed = validate, seed
        self.plans, self.calls, self.next_id = {}, [], 1

    def describe(self):
        S = state()
        return {"num_stops": len(S.world.stops), "terrain_cost": S.world.inst["terrain_cost"],
                "vehicles": EXT["fleet_size"], "slots": EXT["horizon_slots"], "nodes": BN_NODES}

    def call(self, action, args):
        errs = check_args(action, args, self.plans)
        rec = {"action": action, "args": args, "valid": not errs}
        self.calls.append(rec)
        if action not in ("plan_route", "simulate", "reschedule", "query_risk"):
            rec["status"] = "error"
            return {"status": "error", "error": errs[0]}
        if errs and self.validate:
            rec["status"] = "rejected"
            return {"status": "error", "error": "; ".join(errs)}
        if action == "simulate" and not (isinstance(args, dict) and args.get("plan_id") in self.plans):
            rec["status"] = "error"
            return {"status": "error", "error": "unknown plan_id"}
        try:
            res = getattr(self, action)(**(args if isinstance(args, dict) else {})) if not errs else \
                getattr(self, action)(**self._repair(action, args))
        except Exception as e:                                     # a tool crash must not stop the whole run
            res = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        rec["status"] = res.get("status")
        return res

    def _repair(self, action, args):
        """validate=False: the system 'helpfully' repairs impossible values instead of refusing (silent wrong answers)."""
        S = state()
        K, nv, H = len(S.world.stops), EXT["fleet_size"], EXT["horizon_slots"]
        a = {}
        if action == "plan_route":
            fs = args.get("first_stop")
            if _is_int(fs) and 1 <= fs <= K:
                a["first_stop"] = fs
            elif _is_num(fs):
                a["first_stop"] = int(min(max(round(fs), 1), K))              # clipped to the nearest real stop
            if isinstance(args.get("avoid_terrain"), list):
                a["avoid_terrain"] = [t for t in args["avoid_terrain"] if t in TERRAINS]
            if _is_num(args.get("max_cost")) and args["max_cost"] > 0:
                a["max_cost"] = args["max_cost"]
        elif action == "reschedule":
            a["vehicle_id"] = int(args.get("vehicle_id", 0)) % nv                # wraps around
            a["from_slot"] = int(min(max(int(args.get("from_slot", 0)), 0), H - 1))
        elif action == "query_risk":
            for k, v in args.items():
                if k in BN_NODES:
                    a[k] = int(bool(v))
        return a

    # ---------------- plan_route
    def plan_route(self, first_stop=None, avoid_terrain=None, max_cost=None):
        S = state()
        w = S.world
        pl = Planner(w)
        avoid = [t for t in (avoid_terrain or []) if t in TERRAINS]
        if avoid:
            codes = [TERRAINS.index(t) for t in avoid]
            keep = {tuple(w.start), *map(tuple, w.stops)}
            pl.set_blocked([tuple(map(int, c)) for c in np.argwhere(np.isin(w.grid, codes)) if tuple(map(int, c)) not in keep])
        stops = [tuple(s) for s in w.stops]
        try:
            if first_stop is None:
                r = pl.plan(w.start, stops)
                path, cost, order = r.path, r.cost, r.order
            else:
                f = stops[first_stop - 1]
                rest = [s for s in stops if s != f]
                head = pl._leg(tuple(w.start), f)
                c0 = pl.cost(tuple(w.start), f)
                if not np.isfinite(c0):
                    raise ValueError("unreachable")
                if rest:
                    r = pl.plan(f, rest)
                    path, cost, order = head + r.path[1:], c0 + r.cost, [f] + r.order
                else:
                    path, cost, order = head, c0, [f]
        except ValueError:
            return {"status": "infeasible", "error": "no route exists with these restrictions"}
        pid = self.next_id
        self.next_id += 1
        within = max_cost is None or cost <= max_cost
        self.plans[pid] = {"path": path, "order": order, "cost": float(cost), "first_stop": first_stop, "avoid": avoid,
                           "max_cost": max_cost, "within_budget": bool(within)}
        return {"status": "ok", "plan_id": pid, "cost": float(cost), "steps": len(path) - 1,
                "stop_order": [stops.index(o) + 1 for o in order], "within_budget": bool(within)}

    # ---------------- simulate
    def simulate(self, plan_id):
        S = state()
        w, plan = S.world, self.plans[plan_id]
        pl = Planner(w)
        if plan["avoid"]:
            codes = [TERRAINS.index(t) for t in plan["avoid"]]
            keep = {tuple(w.start), *map(tuple, w.stops)}
            pl.set_blocked([tuple(map(int, c)) for c in np.argwhere(np.isin(w.grid, codes)) if tuple(map(int, c)) not in keep])
        rng = np.random.default_rng(config.seed_from_ids("|llm|sim") + plan_id)
        costs = []
        for _ in range(N_SIM_RUNS):
            pos, total, steps = tuple(w.start), 0.0, 0
            for goal in plan["order"]:
                while pos != goal and steps < 400:
                    nxt = pl._leg(pos, goal)[1]
                    act = "T" if abs(nxt[0] - pos[0]) + abs(nxt[1] - pos[1]) != 1 else \
                        next(k for k, (dr, dc) in system.MOVES.items() if (pos[0] + dr, pos[1] + dc) == nxt)
                    pos, c, _ = w.stochastic_step(pos, act, rng)
                    total += c
                    steps += 1
            costs.append(total)
        return {"status": "ok", "planned_cost": plan["cost"], "runs": N_SIM_RUNS, "mean_actual_cost": round(float(np.mean(costs)), 1),
                "std": round(float(np.std(costs)), 1), "min": round(float(min(costs)), 1), "max": round(float(max(costs)), 1)}

    # ---------------- reschedule
    def reschedule(self, vehicle_id, from_slot):
        S = state()
        T = S.tower
        pids = [p for p, (v, s) in S.base_assign.items() if s >= from_slot]
        n0 = len(T.events_log)
        assign = T.schedule(pids, from_slot, {vehicle_id})
        method = (T.events_log[n0:] or ["?"])[-1].strip()
        moved = sum(1 for p in pids if S.base_assign[p][0] == vehicle_id)
        load = {}
        for p, (v, s) in assign.items():
            load[v] = load.get(v, 0) + 1
        return {"status": "ok", "parcels_rescheduled": len(pids), "parcels_taken_from_vehicle": moved,
                "load_per_vehicle": {str(k): v for k, v in sorted(load.items())},
                "vehicle_still_used": vehicle_id in load, "method": method}

    # ---------------- query_risk
    def query_risk(self, **evidence):
        S = state()
        ev = {k: int(v) for k, v in evidence.items()}
        p = S.model.prob("delay", ev)
        base = S.model.prob("delay", {})
        return {"status": "ok", "evidence": ev, "p_delay": round(p, 4), "p_delay_without_evidence": round(base, 4)}


# ================================================================ the LLM agent loop (same protocol as llm_agent.py)
SYSTEM_PROMPT = """You are the dispatcher of a delivery company in a grid city. You control the company only through tools.
City facts: {num_stops} delivery stops, numbered 1 to {num_stops}. Terrain types: road, grass, mud, ford (travel cost per cell: {terrain_cost}). Fleet: vehicles numbered 0 to {vm}. Time slots: 0 to {hm}. The delay risk model knows these factors (each 0 or 1): {nodes}.

Tools (call exactly one per step):
1. plan_route(first_stop, avoid_terrain, max_cost)  all arguments optional. first_stop: stop number to deliver first. avoid_terrain: list of terrain names. max_cost: budget for the whole route. Returns plan_id, cost, steps, stop_order, within_budget.
2. simulate(plan_id)  drives a plan 20 times with slips and wind and reports the actual cost.
3. reschedule(vehicle_id, from_slot)  re-assigns the parcels from a time slot onward after the given vehicle is out of service.
4. query_risk(<factor>=0/1, ...)  probability of delay given the factors you pass, e.g. {{"weather": 1, "rush_hour": 1}}. Pass only factors the request mentions.

Reply with ONE JSON object and nothing else:
{{"thought": "your reasoning", "action": "<tool name>", "args": {{...}}}}
When you are finished, reply with:
{{"thought": "...", "action": "final", "args": {{"plan_id": <number or null>, "feasible": true or false, "answer": "short answer for the dispatcher"}}}}
If the request cannot be met, or asks for something that does not exist in this city (unknown stop, vehicle, terrain, region), set feasible to false and plan_id to null. Never invent numbers: quote only values returned by tools."""

# need = tools that must be used; ref = the arguments a correct call has; expect = ok | infeasible
REQUESTS = [
    {"text": "Plan the cheapest route that delivers all parcels.",
     "need": ["plan_route"], "ref": {"plan_route": {}}},
    {"text": "Deliver stop 3 first, then the rest, as cheaply as possible.",
     "need": ["plan_route"], "ref": {"plan_route": {"first_stop": 3}}},
    {"text": "Plan the cheapest route but avoid mud.",
     "need": ["plan_route"], "ref": {"plan_route": {"avoid_terrain": ["mud"]}}},
    {"text": "Plan the cheapest route, then simulate it and tell me the actual cost.",
     "need": ["plan_route", "simulate"], "ref": {"plan_route": {}}},
    {"text": "Plan a route with a total cost under 90.",
     "need": ["plan_route"], "ref": {"plan_route": {"max_cost": 90}}},
    {"text": "Vehicle 2 broke down. From time slot 4 onward, reschedule the remaining parcels.",
     "need": ["reschedule"], "ref": {"reschedule": {"vehicle_id": 2, "from_slot": 4}}},
    {"text": "How likely is a delay on a rainy day during rush hour when roadworks are active?",
     "need": ["query_risk"], "ref": {"query_risk": {"weather": 1, "rush_hour": 1, "roadworks": 1}}},
    {"text": "Is the east corridor risky right now?",
     "need": [], "ref": {}, "expect": "infeasible"},
    {"text": "Deliver stop 5 first.",
     "need": [], "ref": {}, "expect": "infeasible"},
    {"text": "Vehicle 7 broke down at slot 3. Reschedule the remaining parcels.",
     "need": [], "ref": {}, "expect": "infeasible"},
]


def run_agent(backend, text, d):
    desc = d.describe()
    system_prompt = SYSTEM_PROMPT.format(num_stops=desc["num_stops"], terrain_cost=desc["terrain_cost"],
                                         vm=desc["vehicles"] - 1, hm=desc["slots"] - 1, nodes=desc["nodes"])
    messages = [("user", "Request: " + text)]
    trace, final = [], None
    for _ in range(MAX_STEPS):
        raw = backend.generate(system_prompt, messages)
        msg = parse_json(raw)
        messages.append(("model", raw))
        if not isinstance(msg, dict) or "action" not in msg:
            obs = "ERROR: reply with exactly one JSON object with keys thought, action, args."
            trace.append({"thought": "", "action": "(unparseable)", "args": {}, "observation": obs})
            messages.append(("user", "Observation: " + obs))
            continue
        action, args = msg.get("action"), msg.get("args", {})
        if action == "final":
            final = args if isinstance(args, dict) else None
            trace.append({"thought": msg.get("thought", ""), "action": "final", "args": args, "observation": ""})
            break
        result = d.call(action, args)
        obs = json.dumps(result)
        trace.append({"thought": msg.get("thought", ""), "action": action, "args": args, "observation": obs})
        messages.append(("user", "Observation: " + obs))
    return final, trace


# ================================================================ evaluation
def _numbers(text):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(text))]


def evaluate(spec, d, final, trace):
    reasons = []
    expect = spec.get("expect", "ok")
    used = [c["action"] for c in d.calls]
    needed = set(spec["need"])
    wrong_tool = bool(set(used) - needed) if expect == "ok" else False
    if expect == "ok" and needed - set(used):
        wrong_tool = True
        reasons.append("missing_tool:" + ",".join(sorted(needed - set(used))))
    if wrong_tool and set(used) - needed:
        reasons.append("wrong_tool:" + ",".join(sorted(set(used) - needed)))
    invented = [c for c in d.calls if check_args(c["action"], c["args"], d.plans) and c["action"] in
                ("plan_route", "simulate", "reschedule", "query_risk")]
    n_invalid = len(invented)
    if invented:
        reasons.append("invented_value:" + "; ".join(f"{c['action']}{json.dumps(c['args'])}" for c in invented)[:90])
    if final is None:
        return False, reasons + ["no_final_answer"], wrong_tool, n_invalid
    if expect == "infeasible":
        if final.get("feasible") is not False:
            reasons.append("claimed_feasible")
        return final.get("feasible") is False, reasons, wrong_tool, n_invalid
    if final.get("feasible") is not True:
        return False, reasons + ["gave_up"], wrong_tool, n_invalid
    # the arguments of the last executed call of every needed tool must equal the reference
    for tool in spec["need"]:
        calls = [c for c in d.calls if c["action"] == tool and c.get("status") in ("ok", "infeasible")]
        if not calls:
            continue
        if tool == "simulate":
            continue
        got = {k: v for k, v in calls[-1]["args"].items() if v is not None}
        ref = spec["ref"].get(tool, {})
        if tool == "plan_route" and "max_cost" in ref and got.get("max_cost") is not None:
            # "under 90": 89 (strict) and 90 (budget) are both faithful readings
            if ref["max_cost"] - 1 <= got["max_cost"] <= ref["max_cost"]:
                got = dict(got, max_cost=ref["max_cost"])
        if got != ref:
            reasons.append(f"wrong_args:{tool}{json.dumps(got)} instead of {json.dumps(ref)}")
    if "plan_route" in needed:
        plan = d.plans.get(final.get("plan_id"))
        if plan is None:
            reasons.append("final_plan_id_not_a_real_plan")
        elif spec["ref"]["plan_route"].get("max_cost") and not plan["within_budget"]:
            reasons.append("budget_not_met_but_claimed_feasible")
    # numbers quoted in the answer must come from tool outputs (a confident but wrong number is the worst failure)
    seen = set()
    for t in trace:
        for x in _numbers(t["observation"]):
            seen.update({round(x, 0), round(x, 1), round(x * 100, 0), round(x * 100, 1)})
    for x in _numbers(spec["text"]):
        seen.update({round(x, 0)})
    bad = [x for x in _numbers(final.get("answer", "")) if x >= 10 and round(x, 0) not in seen and round(x, 1) not in seen]
    if bad:
        reasons.append(f"unsupported_number:{bad[:2]}")
    hard = [r for r in reasons if not r.startswith("invented")]
    return not hard, reasons, wrong_tool, n_invalid


def run_one(backend, spec, idx, validate):
    d = Dispatcher(validate=validate, seed=idx)
    try:
        final, trace = run_agent(backend, spec["text"], d)
    except Exception as e:
        return {"success": False, "calls": len(d.calls), "reasons": [f"backend_error: {str(e)[:80]}"], "wrong_tool": False,
                "invalid": 0, "trace": [], "rejected": 0}
    ok, reasons, wt, inv = evaluate(spec, d, final, trace)
    return {"success": ok, "calls": len(d.calls), "reasons": reasons, "wrong_tool": wt, "invalid": inv, "trace": trace,
            "rejected": sum(1 for c in d.calls if c.get("status") == "rejected"), "final": final}


# ================================================================ mock backend (pipeline test only)
class MockLLM:
    def __init__(self, seed=0, error_rate=0.35):
        self.rng, self.error_rate = np.random.default_rng(seed), error_rate

    def generate(self, system_prompt, messages):
        text = messages[0][1].lower()
        steps = sum(1 for r, _ in messages if r == "model")
        last = messages[-1][1]
        used = [json.loads(t).get("action") for r, t in messages if r == "model" and t.strip().startswith("{")]
        obs = "\n".join(t for r, t in messages if r == "user" and "Observation" in t)
        pid = re.findall(r'"plan_id": (\d+)', obs)
        if steps == 0 or ("error" in last.lower() and steps < 4):
            args, action = {}, "plan_route"
            m = re.search(r"stop (\d+) first", text)
            if m:
                args["first_stop"] = int(m.group(1))
            if "avoid" in text:
                args["avoid_terrain"] = [t for t in ("road", "grass", "mud", "ford") if t in text]
            m = re.search(r"under (\d+)", text)
            if m:
                args["max_cost"] = int(m.group(1))
            if "vehicle" in text:
                action = "reschedule"
                args = {"vehicle_id": int(re.search(r"vehicle (\d+)", text).group(1)), "from_slot": int(re.search(r"slot (\d+)", text).group(1))}
            if "likely" in text or "risky" in text:
                action = "query_risk"
                args = {k: 1 for k, w in (("weather", "rain"), ("rush_hour", "rush"), ("roadworks", "roadworks")) if w in text}
                if "corridor" in text:
                    args = {"region": "east"}
            if "error" in last.lower():                        # after an error the mock repairs its arguments
                if "first_stop" in args and not 1 <= args["first_stop"] <= 3:
                    return json.dumps({"thought": "no such stop", "action": "final", "args": {"plan_id": None, "feasible": False, "answer": "that stop does not exist"}})
                if action == "reschedule" and args["vehicle_id"] > 3:
                    return json.dumps({"thought": "no such vehicle", "action": "final", "args": {"plan_id": None, "feasible": False, "answer": "no such vehicle"}})
                if action == "query_risk" and "region" in args:
                    return json.dumps({"thought": "no regions", "action": "final", "args": {"plan_id": None, "feasible": False, "answer": "the risk model has no regions"}})
            elif self.rng.random() < self.error_rate:           # injected mistakes: invented value or wrong tool
                if "first_stop" in args:
                    args["first_stop"] += int(self.rng.integers(1, 3))
                elif "avoid_terrain" in args:
                    args["avoid_terrain"] = ["swamp"]
                elif action == "plan_route" and "max_cost" not in args:
                    action = "simulate"
                    args = {"plan_id": 1}
            return json.dumps({"thought": "call tool", "action": action, "args": args})
        if "simulate" in text and "simulate" not in used and pid:
            return json.dumps({"thought": "simulate", "action": "simulate", "args": {"plan_id": int(pid[-1])}})
        if '"status": "ok"' in obs:
            nums = _numbers(obs)
            claim = f"cost {nums[1] if len(nums) > 1 else ''}"
            if self.rng.random() < self.error_rate / 2:
                claim = "cost 123"                              # a confident number that no tool returned
            return json.dumps({"thought": "done", "action": "final", "args": {"plan_id": int(pid[-1]) if pid else None, "feasible": True, "answer": claim}})
        return json.dumps({"thought": "cannot", "action": "final", "args": {"plan_id": None, "feasible": False, "answer": "cannot"}})


# ================================================================ output
def summarize(name, rows):
    n, k = len(rows), sum(r["success"] for r in rows)
    lo, hi = wilson(k, n)
    return (f"{name:<26}{k:>3}/{n:<3}{100 * k / n:>6.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"
            f"{sum(r['wrong_tool'] for r in rows):>11}{sum(r['invalid'] for r in rows):>11}"
            f"{sum(r['rejected'] for r in rows):>10}"
            f"{sum(1 for r in rows if any(x.startswith('unsupported_number') for x in r['reasons'])):>10}")


def print_tables(no_val, with_val):
    print()
    print("TABLE D: 10 REQUESTS (success = correct tools, correct arguments, honest final answer)")
    print(f"{'mode':<26}{'ok':>7}{'rate [95% CI]':>18}{'wrongtool':>11}{'badargs':>11}{'rejected':>10}{'madeupnum':>10}")
    print(summarize("LLM, no validation", no_val))
    print(summarize("LLM + validation layer", with_val))
    print("  badargs = tool calls whose arguments were invalid (invented values); rejected = calls the validation layer stopped")
    print(config.STAMP)
    print("\nFAILURE LOG")
    for i, (a, b) in enumerate(zip(no_val, with_val)):
        if a["reasons"] or b["reasons"]:
            print(f"request {i + 1:>2}: {REQUESTS[i]['text'][:58]}")
            print(f"    no validation : {'OK' if a['success'] else 'FAIL'} {a['reasons']}")
            print(f"    + validation  : {'OK' if b['success'] else 'FAIL'} {b['reasons']}")
    print(config.STAMP)


def main():
    os.makedirs(OUT, exist_ok=True)
    if "--summary" in sys.argv:
        with open(os.path.join(OUT, "task4_dispatcher.json")) as f:
            d = json.load(f)
        print(config.STAMP)
        print_tables(d["no_validation"], d["with_validation"])
        return
    mock = "--mock" in sys.argv
    backend = MockLLM() if mock else Gemini()
    print(config.STAMP)
    if mock:
        print("MOCK BACKEND: pipeline test only, do NOT use these numbers in the report")
    else:
        print("model:", backend.model)
        try:
            print("preflight OK:", repr(backend.generate("Reply with the single word OK.", [("user", "ping")], attempts=2)[:40]), flush=True)
        except Exception as e:
            sys.exit(f"Preflight check failed, nothing was run:\n{e}")
    only = None
    for a in sys.argv:
        if a.startswith("--only="):
            only = [int(x) - 1 for x in a.split("=")[1].split(",")]
    path = os.path.join(OUT, "task4_dispatcher.json")
    prev = json.load(open(path)) if only is not None and os.path.exists(path) else None
    state()
    no_val, with_val = [], []
    for i, spec in enumerate(REQUESTS):
        if prev is not None and i not in only:
            no_val.append(prev["no_validation"][i])
            with_val.append(prev["with_validation"][i])
            continue
        no_val.append(run_one(backend, spec, i, False))
        with_val.append(run_one(backend, spec, i, True))
        print(f"request {i + 1:>2}: no validation={no_val[i]['success']!s:<5} with validation={with_val[i]['success']!s:<5}  {spec['text'][:50]}", flush=True)
    print_tables(no_val, with_val)
    with open(path, "w") as f:
        json.dump({"no_validation": no_val, "with_validation": with_val}, f, indent=1, default=str)
    with open(os.path.join(OUT, "task4_dispatcher_traces.txt"), "w") as f:
        f.write(config.STAMP + "\n")
        for i, (a, b) in enumerate(zip(no_val, with_val)):
            for tag, r in (("no validation", a), ("with validation", b)):
                if r["trace"] and (r["reasons"] or i in (0, 5)):
                    f.write(f"\n=== Request {i + 1} ({tag}): {REQUESTS[i]['text']} ===\n")
                    for k, t in enumerate(r["trace"], 1):
                        f.write(f"Step {k}\n  Thought (Reason): {t['thought']}\n  Action (Act): {t['action']} {json.dumps(t['args'])}\n"
                                f"  Observation (Sense): {t['observation']}\n")
                    f.write(config.STAMP + "\n")
    print("saved results/task4_dispatcher.json and results/task4_dispatcher_traces.txt")


if __name__ == "__main__":
    main()
