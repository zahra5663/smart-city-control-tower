"""task1_rival.py - Task 1: adversarial search against the rival.

Uses the OEL game (game.py: Search = Minimax / Alpha-Beta, Game = 7x7 window and evaluation functions) and the
stochastic game loop (simulator.py: run_game, slips and wind, replanning after every move).

Experiments
  1. Nodes searched by Minimax and by Alpha-Beta (without and with move ordering) at every depth, on the same
     positions; the root values must agree (Alpha-Beta must not change the answer).
  2. Tuning the feature weights of the evaluation function (4 features: parcels delivered, route cost to go,
     distance to the rival, race margin) with a small grid, on TUNING seeds.
  3. A final evaluation of the tuned and the default weights on 40 NEW games: wins / draws / losses with Wilson
     95% confidence intervals, and how often replanning was needed.

Run:  python task1_rival.py      (writes results/task1_*)
"""
import csv
import itertools
import math
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from world import World
from heuristics import Heuristics
from game import Game, Search, DEFAULT_WEIGHTS
from simulator import run_game, rival_start_for

OUT = "results"
DEPTHS = list(range(1, 8))          # search depths for the node-count table
N_POSITIONS = 8                     # positions used for the node-count table
AGENT_DEPTH = 4                     # look-ahead of our vehicle in the games
TUNE_GAMES = 60                     # games per weight set in the tuning experiment
EVAL_GAMES = 100                    # games in the final evaluation (spec: at least 30)
MAX_TURNS = 120
GRID = {"safety": [1.0, 3.0, 6.0], "margin": [1.0, 3.0, 6.0]}      # weights tuned (all 4 features stay active); delivered=100, cost=1 fixed


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mean_ci(xs, z=1.96):
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 2:
        return float(xs.mean()), 0.0
    return float(xs.mean()), float(z * xs.std(ddof=1) / math.sqrt(len(xs)))


def make_game(world, heur, weights=None):
    return Game(world, heur, weights=weights, window=world.params["game_window"])


def play(world, game, indices, seed_tag):
    res = []
    for i in indices:
        rs = rival_start_for(world, i)
        seed = config.seed_from_ids(seed_tag) + i
        res.append(run_game(world, game, rs, seed, agent_depth=AGENT_DEPTH, max_turns=MAX_TURNS,
                            rival_speed=world.params["rival_speed"]))
    return res


def summarize(res):
    n = len(res)
    w = sum(r["result"] == "win" for r in res)
    d = sum(r["result"] == "draw" for r in res)
    l = sum(r["result"] == "loss" for r in res)
    turns = sum(r["turns"] for r in res)
    return {"n": n, "win": w, "draw": d, "loss": l, "turns": turns,
            "slips": sum(r["slips"] for r in res), "winds": sum(r["winds"] for r in res),
            "dev": sum(r["deviations"] for r in res),
            "games_replan": sum(r["deviations"] > 0 for r in res),
            "cost_win": [r["cost"] for r in res if r["result"] == "win"],
            "agent_nodes": float(np.mean([r["agent_nodes"] / max(r["turns"], 1) for r in res]))}


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    world = World()
    heur = Heuristics(world)
    inst = world.inst
    out(config.STAMP)
    out("TASK 1: RIVAL AGENT")
    out(f"instance {inst['instance_id']} | rival: {inst['adversary']}, search depth {inst['adversary_search_depth']} | "
        f"slip {world.slip_p} | wind {world.wind_p} | window {2 * world.params['game_window'] + 1}x"
        f"{2 * world.params['game_window'] + 1} | rival speed {world.params['rival_speed']} | "
        f"agent depth {AGENT_DEPTH}")
    out(f"evaluation function (4 features): {DEFAULT_WEIGHTS}")
    out("  delivered = parcels delivered, cost = path cost so far + heuristic cost to finish, safety = distance to rival "
        "(capped at 8), margin = how many steps earlier we reach a stop than the rival (capped at +-10)")

    # ------------------------------------------------------------ 1. nodes per depth
    game = make_game(world, heur)
    S = Search(game)
    positions = []
    rng = np.random.default_rng(config.seed_from_ids("|t1|positions"))
    for i in range(N_POSITIONS):
        rs = rival_start_for(world, i)
        positions.append((world.start, rs, 0))
    out("")
    out(f"NODES SEARCHED (mean over {N_POSITIONS} start positions, agent to move, interceptor evaluation for the rival)")
    out(f"  {'depth':>5}{'Minimax':>12}{'AlphaBeta':>12}{'AB+ordering':>13}{'AB saves':>10}{'ordered saves':>15}{'values equal':>14}")
    node_rows = []
    for d in DEPTHS:
        counts = {"mm": [], "ab": [], "abo": []}
        equal = True
        for apos, rpos, mask in positions:
            v_mm, _ = S.run(apos, rpos, mask, d, "A", "agent", False, False)
            counts["mm"].append(S.nodes)
            v_ab, _ = S.run(apos, rpos, mask, d, "A", "agent", True, False)
            counts["ab"].append(S.nodes)
            v_abo, _ = S.run(apos, rpos, mask, d, "A", "agent", True, True)
            counts["abo"].append(S.nodes)
            equal &= abs(v_mm - v_ab) < 1e-9 and abs(v_mm - v_abo) < 1e-9
        m, a, o = (float(np.mean(counts[k])) for k in ("mm", "ab", "abo"))
        node_rows.append((d, m, a, o, equal))
        out(f"  {d:>5}{m:>12.0f}{a:>12.0f}{o:>13.0f}{1 - a / m:>10.1%}{1 - o / m:>15.1%}{'yes' if equal else 'NO':>14}")
    assert all(r[4] for r in node_rows), "Alpha-Beta changed the minimax value"
    out("  (AB saves = share of Minimax nodes that Alpha-Beta did not have to visit; the root value is identical)")
    out(config.STAMP)

    # ------------------------------------------------------------ 2. weight tuning
    out("")
    out(f"WEIGHT TUNING ({TUNE_GAMES} games per weight set, tuning seeds only; delivered={DEFAULT_WEIGHTS['delivered']:.0f}, "
        f"cost={DEFAULT_WEIGHTS['cost']:.0f} fixed)")
    out(f"  {'safety':>7}{'margin':>8}{'win':>5}{'draw':>6}{'loss':>6}{'mean cost (wins)':>18}")
    tune_idx = range(100, 100 + TUNE_GAMES)
    tune_rows = []
    t0 = time.perf_counter()
    for sw, mw in itertools.product(GRID["safety"], GRID["margin"]):
        g = make_game(world, heur, {"safety": sw, "margin": mw})
        s = summarize(play(world, g, tune_idx, "|t1|tune"))
        cw = float(np.mean(s["cost_win"])) if s["cost_win"] else float("nan")
        tune_rows.append((sw, mw, s["win"], s["draw"], s["loss"], cw))
        out(f"  {sw:>7.1f}{mw:>8.1f}{s['win']:>5}{s['draw']:>6}{s['loss']:>6}{cw:>18.1f}")
    best = sorted(tune_rows, key=lambda r: (-r[2], r[4], r[5] if r[5] == r[5] else 1e9))[0]
    out(f"  tuning took {time.perf_counter() - t0:.0f}s; best (most wins, then fewest losses, then lowest cost): "
        f"safety={best[0]}, margin={best[1]}")
    spread = max(r[2] for r in tune_rows) - min(r[2] for r in tune_rows)
    out(f"  note: wins differ by only {spread} of {TUNE_GAMES} games across the grid, so differences between "
        f"neighbouring weight sets are small compared with the game-to-game noise")
    out(config.STAMP)
    tuned = {"safety": best[0], "margin": best[1]}

    # ------------------------------------------------------------ 3. final evaluation
    out("")
    out(f"FINAL EVALUATION ({EVAL_GAMES} new games per setting, same games for every setting, Wilson 95% confidence intervals)")
    eval_idx = range(1000, 1000 + EVAL_GAMES)
    settings = [("tuned weights", tuned), ("default weights", {}),
                ("ablation: no safety/margin", {"safety": 0.0, "margin": 0.0})]
    final = {}
    out(f"  {'setting':<30}{'wins':>6}{'draws':>7}{'losses':>8}   {'win rate [95% CI]':<24}{'loss rate [95% CI]':<24}")
    for name, wts in settings:
        g = make_game(world, heur, wts)
        res = play(world, g, eval_idx, "|t1|eval")
        s = summarize(res)
        final[name] = (s, res)
        lw, uw = wilson(s["win"], s["n"])
        ll, ul = wilson(s["loss"], s["n"])
        out(f"  {name:<30}{s['win']:>6}{s['draw']:>7}{s['loss']:>8}   "
            f"{s['win'] / s['n']:.2f} [{lw:.2f}, {uw:.2f}]      {s['loss'] / s['n']:.2f} [{ll:.2f}, {ul:.2f}]")
    out(f"  tuned weights: {dict(DEFAULT_WEIGHTS, **tuned)}")
    out(config.STAMP)

    s, res = final["tuned weights"]
    out("")
    out("REPLANNING (tuned weights)")
    rate = s["dev"] / max(s["turns"], 1)
    out(f"  moves made: {s['turns']} in {s['n']} games | slips: {s['slips']} | wind pushes: {s['winds']} | "
        f"moves that ended somewhere else than planned (replan needed): {s['dev']}")
    out(f"  replans per game: {s['dev'] / s['n']:.2f} | replan rate per move: {rate:.1%} (slip probability {world.slip_p}, "
        f"wind probability {world.wind_p}) | games with at least one replan: {s['games_replan']}/{s['n']}")
    out("  (the vehicle searches again from its real position before every move, so a slip costs no extra "
        "machinery: the next search starts from the new cell)")
    out(f"  mean nodes per vehicle move at depth {AGENT_DEPTH}: {s['agent_nodes']:.0f}")
    out(config.STAMP)

    # ------------------------------------------------------------ files and plots
    with open(os.path.join(OUT, "task1_nodes.csv"), "w", newline="") as f:
        f.write("# " + config.STAMP + "\n")
        wr = csv.writer(f)
        wr.writerow(["depth", "minimax", "alphabeta", "alphabeta_ordered", "values_equal"])
        for r in node_rows:
            wr.writerow([r[0], f"{r[1]:.1f}", f"{r[2]:.1f}", f"{r[3]:.1f}", r[4]])
    with open(os.path.join(OUT, "task1_games.csv"), "w", newline="") as f:
        f.write("# " + config.STAMP + "\n")
        wr = csv.writer(f)
        wr.writerow(["setting", "game", "result", "turns", "cost", "slips", "winds", "replans", "agent_nodes"])
        for name, (_, rs) in final.items():
            for i, r in enumerate(rs):
                wr.writerow([name, i, r["result"], r["turns"], f"{r['cost']:.1f}", r["slips"], r["winds"],
                             r["deviations"], r["agent_nodes"]])
    with open(os.path.join(OUT, "task1_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ds = [r[0] for r in node_rows]
    ax.semilogy(ds, [r[1] for r in node_rows], "o-", label="Minimax")
    ax.semilogy(ds, [r[2] for r in node_rows], "s-", label="Alpha-Beta")
    ax.semilogy(ds, [r[3] for r in node_rows], "^-", label="Alpha-Beta + move ordering")
    ax.set_xlabel("search depth (plies)")
    ax.set_ylabel("nodes searched (log scale)")
    ax.set_title("Task 1: nodes searched per depth")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.text(0.5, 0.005, config.STAMP, ha="center", fontsize=7)
    fig.savefig(os.path.join(OUT, "task1_nodes.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(final)
    x = np.arange(len(names))
    for k, (key, col) in enumerate((("win", "#2e8b57"), ("draw", "#999999"), ("loss", "#c0392b"))):
        vals, lo, hi = [], [], []
        for nm in names:
            s_ = final[nm][0]
            p = s_[key] / s_["n"]
            l_, u_ = wilson(s_[key], s_["n"])
            vals.append(p)
            lo.append(p - l_)
            hi.append(u_ - p)
        ax.bar(x + (k - 1) * 0.26, vals, 0.26, yerr=[lo, hi], capsize=3, color=col, label=key)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel(f"share of {EVAL_GAMES} games (95% Wilson CI)")
    ax.set_title("Task 1: results against the rival")
    ax.legend()
    fig.text(0.5, 0.005, config.STAMP, ha="center", fontsize=7)
    fig.savefig(os.path.join(OUT, "task1_results.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    out("")
    out("files written to results/: task1_report.txt, task1_nodes.csv, task1_games.csv, task1_nodes.png, task1_results.png")
    out(config.STAMP)
    with open(os.path.join(OUT, "task1_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
