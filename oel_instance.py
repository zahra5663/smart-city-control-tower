"""CS-370 OEL + semester-project instance generator.
OEL:      python oel_instance.py CMS_ID_1 CMS_ID_2 CMS_ID_3
Project:  python oel_instance.py --project CMS_ID_1 CMS_ID_2 CMS_ID_3   (prints the same OEL instance plus the project extension)

Every plot, table, log and UI screen must print stamp(MEMBERS): the full name and CMS ID of each member."""
import hashlib, json, sys
import numpy as np
from collections import deque

ADVERSARIES = ["chaser", "blocker", "interceptor"]
TWISTS = ["fuel_limit_with_charging_stations", "one_way_streets", "rush_hour_time_varying_costs",
          "fog_partial_observability", "toll_gates_budget", "teleport_tunnels",
          "wind_drift", "rival_steals_parcels"]
TERRAINS = ["road", "grass", "mud", "ford"]

def reachable(grid, start, targets):
    n = len(grid); seen = {start}; q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr, nc = r+dr, c+dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] >= 0 and (nr, nc) not in seen:
                seen.add((nr, nc)); q.append((nr, nc))
    return all(t in seen for t in targets)

def stamp(members):
    """members = [('Full Name', 'CMS ID'), ...] -> one line to print on every output."""
    return " | ".join(f"{name} ({cms})" for name, cms in members)

def make_instance(cms_ids):
    key = "|".join(sorted(r.strip().upper() for r in cms_ids))
    h = hashlib.sha256(key.encode()).hexdigest()
    rng = np.random.default_rng(int(h[:16], 16))
    n = int(rng.integers(20, 41))
    costs = sorted(int(x) for x in rng.choice(np.arange(1, 10), 4, replace=False))
    density = float(rng.uniform(0.15, 0.30))
    while True:
        grid = rng.choice(4, size=(n, n), p=[0.4, 0.3, 0.2, 0.1])
        grid[rng.random((n, n)) < density] = -1          # -1 = blocked
        free = np.argwhere(grid >= 0)
        pick = free[rng.choice(len(free), 1 + int(rng.integers(3, 7)), replace=False)]
        start, stops = tuple(map(int, pick[0])), [tuple(map(int, p)) for p in pick[1:]]
        if reachable(grid.tolist(), start, stops):
            break
    return {"instance_id": h[:8], "grid_size": n, "terrain_cost": dict(zip(TERRAINS, costs)),
            "obstacle_density": round(density, 3), "start": start, "delivery_stops": stops,
            "adversary": str(rng.choice(ADVERSARIES)), "slip_probability": round(float(rng.uniform(0.10, 0.30)), 2),
            "adversary_search_depth": int(rng.integers(3, 7)),
            "twists": [str(t) for t in rng.choice(TWISTS, 2, replace=False)]}, grid

BN_EXTRA_CAUSES = ["roadworks", "driver_fatigue", "vehicle_condition", "sensor_outage", "public_event"]
SPECIAL_CLASSES = ["fragile", "cold_chain", "hazmat"]
DISRUPTIONS = ["road_closure", "vehicle_breakdown", "rush_parcel", "depot_outage", "rival_swarm"]

def make_project_extension(cms_ids):
    """Project extension. Uses a different slice of the same hash, so the OEL instance is unchanged."""
    key = "|".join(sorted(r.strip().upper() for r in cms_ids))
    h = hashlib.sha256(key.encode()).hexdigest()
    rng = np.random.default_rng(int(h[16:32], 16))
    fleet = int(rng.integers(3, 6))
    classes = [str(c) for c in rng.choice(SPECIAL_CLASSES, 2, replace=False)]
    while True:   # every special class must be supported by at least one vehicle
        caps = [["standard"] + [c for c in classes if rng.random() < 0.5] for _ in range(fleet)]
        if all(any(c in v for v in caps) for c in classes):
            break
    horizon = int(rng.choice([8, 10, 12]))
    slots = sorted(int(x) for x in rng.choice(np.arange(2, horizon - 1), 3, replace=False))
    events = []
    for slot, kind in zip(slots, rng.choice(DISRUPTIONS, 3, replace=False)):
        kind = str(kind)
        target = {"road_closure": int(rng.integers(0, 4)), "vehicle_breakdown": int(rng.integers(0, fleet)),
                  "rush_parcel": int(rng.integers(3, 7)), "depot_outage": int(rng.integers(1, 3)),
                  "rival_swarm": int(rng.integers(2, 5))}[kind]   # road segment idx / vehicle idx / #parcels / outage slots / #rival moves
        events.append({"slot": slot, "type": kind, "target": target})
    return {"fleet_size": fleet, "vehicle_capacity": int(rng.integers(4, 9)),
            "vehicle_capabilities": caps, "special_parcel_classes": classes,
            "parcels_per_day": int(rng.integers(30, 61)), "stress_test_parcels": int(rng.integers(100, 151)),
            "horizon_slots": horizon, "time_window_width_slots": int(rng.integers(2, 5)),
            "charging_bays": int(rng.integers(1, 3)), "bn_extra_causes": [str(c) for c in rng.choice(BN_EXTRA_CAUSES, 2, replace=False)],
            "risk_lambda": round(float(rng.uniform(0.5, 2.0)), 2), "disruptions": events}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--project"]
    inst, grid = make_instance(args)
    np.save(f"grid_{inst['instance_id']}.npy", grid)
    if "--project" in sys.argv:
        inst = {"oel_instance": inst, "project_extension": make_project_extension(args)}
    print(json.dumps(inst, indent=2))
