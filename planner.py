"""planner.py - OEL planner exposed as plan(start, goals) and cost(a, b).

Wraps the OEL World / DeliveryProblem / astar / Heuristics without changing them.
Supports risk-aware costs (Task 3) and blocked cells (road_closure, Task 4).
"""
import copy
import heapq
from dataclasses import dataclass

import numpy as np

import config
from world import World, MOVES
from search import DeliveryProblem, astar
from heuristics import Heuristics

MAX_EXACT_GOALS = 8   # exact A* uses a 2^k MST table, so large goal sets use nearest-neighbour legs


@dataclass
class Route:
    path: list            # every cell visited, start first
    cost: float           # travel cost under the CURRENT cost map (risk-aware if risk is set)
    order: list           # goals in the order they are first reached
    expanded: int = 0     # A* nodes expanded (0 for nearest-neighbour)
    exact: bool = True


class Planner:
    def __init__(self, world=None):
        self.base = world if world is not None else World()
        self.base_cost = self.base.cost_map.copy()
        self.base_grid = self.base.grid.copy()
        self.risk = np.ones((self.base.n, self.base.n))
        self.blocked = set()
        self._rebuild()

    # ---------- cost-map control ----------
    def _rebuild(self):
        w = copy.copy(self.base)
        grid = self.base_grid.copy()
        for r, c in self.blocked:
            grid[r, c] = -1
        w.grid = grid
        w.cost_map = np.where(grid >= 0, self.base_cost * self.risk, np.inf)
        self.w = w
        self._dist = {}

    def set_risk(self, mult):
        """mult: n x n array, entering a cell costs base_cost * mult[cell]; mult = 1 + lambda * P(delay)."""
        mult = np.asarray(mult, dtype=float)
        if mult.shape != (self.base.n, self.base.n):
            raise ValueError("risk multiplier must be n x n")
        self.risk = mult.copy()
        self._rebuild()

    def clear_risk(self):
        self.set_risk(np.ones((self.base.n, self.base.n)))

    def set_blocked(self, cells):
        self.blocked = {tuple(map(int, c)) for c in cells}
        self._rebuild()

    # ---------- cost(a, b) ----------
    def _dijkstra(self, src):
        if src in self._dist:
            return self._dist[src]
        n = self.w.n
        dist = np.full((n, n), np.inf)
        dist[src] = 0.0
        parent = {src: None}
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for _, v, c in self.w.neighbors(u):
                nd = d + c
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))
        self._dist[src] = (dist, parent)
        return self._dist[src]

    def cost(self, a, b):
        a, b = tuple(a), tuple(b)
        dist, _ = self._dijkstra(a)
        return float(dist[b])

    def _leg(self, a, b):
        _, parent = self._dijkstra(a)
        if b not in parent:
            raise ValueError(f"{b} cannot be reached from {a}")
        cells = []
        while b is not None:
            cells.append(b)
            b = parent[b]
        return cells[::-1]

    # ---------- plan(start, goals) ----------
    def plan(self, start, goals):
        start = tuple(start)
        goals = list(dict.fromkeys(tuple(g) for g in goals))
        todo = [g for g in goals if g != start]
        if not todo:
            return Route([start], 0.0, goals)
        for g in todo:
            if not np.isfinite(self.cost(start, g)):
                raise ValueError(f"goal {g} cannot be reached from {start}")
        if len(goals) <= MAX_EXACT_GOALS:
            return self._plan_exact(start, goals)
        return self._plan_nearest(start, todo)

    def _plan_exact(self, start, goals):
        w = copy.copy(self.w)
        w.start = start
        w.stops = list(goals)
        res = astar(DeliveryProblem(w), Heuristics(w).h_own)
        if res["status"] != "ok":
            raise RuntimeError(f"A* failed: {res['status']}")
        path = self._replay(start, res["actions"])
        return Route(path, res["cost"], self._visit_order(path, goals), res["expanded"], True)

    def _plan_nearest(self, start, goals):
        cur, left, path, total = start, list(goals), [start], 0.0
        while left:
            nxt = min(left, key=lambda g: self.cost(cur, g))
            total += self.cost(cur, nxt)
            path += self._leg(cur, nxt)[1:]
            left.remove(nxt)
            cur = nxt
        return Route(path, total, self._visit_order(path, goals), 0, False)

    def _replay(self, start, actions):
        pos, path = start, [start]
        for a in actions:
            if a == "T":
                pos = self.w.tunnel_map[pos]
            else:
                dr, dc = MOVES[a]
                pos = (pos[0] + dr, pos[1] + dc)
            path.append(pos)
        return path

    @staticmethod
    def _visit_order(path, goals):
        first = {}
        for i, cell in enumerate(path):
            if cell in goals and cell not in first:
                first[cell] = i
        return sorted(first, key=first.get)


# ---------- module-level interface required by the project spec ----------
_default = None


def get_planner():
    global _default
    if _default is None:
        _default = Planner()
    return _default


def plan(start, goals):
    return get_planner().plan(start, goals)


def cost(a, b):
    return get_planner().cost(a, b)


if __name__ == "__main__":
    print(config.STAMP)
    p = get_planner()
    w = p.w
    print("start", w.start, "| stops", w.stops, "| tunnels", w.tunnels)

    for s in w.stops:
        print(f"cost(start, {s}) = {cost(w.start, s):.1f}")

    ref = astar(DeliveryProblem(w), Heuristics(w).h_own)
    r = plan(w.start, w.stops)
    print(f"OEL A*  : cost {ref['cost']:.1f}, expanded {ref['expanded']}")
    print(f"plan()  : cost {r.cost:.1f}, expanded {r.expanded}, order {r.order}, cells {len(r.path)}")
    assert abs(r.cost - ref["cost"]) < 1e-9, "plan() does not match the OEL A*"

    # make the first half of the route risky (P(delay)=0.8, lambda=1.36) and replan
    mult = np.ones((w.n, w.n))
    for cell in r.path[: len(r.path) // 2]:
        mult[cell] = 1 + 1.36 * 0.8
    p.set_risk(mult)
    r2 = plan(w.start, w.stops)
    print(f"risky   : cost {r2.cost:.1f}, route changed: {r2.path != r.path}")
    p.clear_risk()

    # block one non-goal cell on the route (road_closure) and replan.
    # Some cells are chokepoints (blocking them cuts a stop off), so try cells until one leaves a valid plan.
    keep = {tuple(w.start), *map(tuple, w.stops)}
    for cell in r.path:
        if cell in keep:
            continue
        p.set_blocked([cell])
        try:
            r3 = plan(w.start, w.stops)
        except ValueError:
            continue
        print(f"blocked {cell}: cost {r3.cost:.1f}, route changed: {r3.path != r.path}")
        break
    else:
        print("blocked : no single closure on this route leaves a feasible plan")
    p.set_blocked([])

    print("all checks passed")
    print(config.STAMP)
