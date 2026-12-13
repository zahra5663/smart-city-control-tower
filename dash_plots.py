"""dash_plots.py - matplotlib figures of the dashboard (kept apart from Streamlit so they can be tested alone)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from dash_data import CLASS_COLOR, VEH_COLOR

TERRAIN_COL = {2: "#d9d9d9", 5: "#b7dfa3", 8: "#b08968", 9: "#8ecae6"}    # road, grass, mud, ford (cost values)
TERRAIN_NAME = {2: "road", 5: "grass", 8: "mud", 9: "ford"}


def _terrain_image(cost_map):
    n = cost_map.shape[0]
    img = np.zeros((n, n, 3))
    for r in range(n):
        for c in range(n):
            v = cost_map[r, c]
            col = "#333333" if not np.isfinite(v) else TERRAIN_COL.get(int(v), "#eeeeee")
            img[r, c] = matplotlib.colors.to_rgb(col)
    return img


def draw_map(rec, k, trails=True, show_zones=True, show_risk=False, show_parcels=True, ax=None, size=5.6):
    """Map of the city at frame k of a recorded day."""
    frames = rec["frames"]
    k = max(0, min(k, len(frames) - 1))
    f = frames[k]
    cm = rec["cost_map"]
    n = cm.shape[0]
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(_terrain_image(cm), origin="upper", extent=(-0.5, n - 0.5, n - 0.5, -0.5), interpolation="nearest")
    if show_risk and rec["risk_map"] is not None:
        rm = np.where(np.isfinite(cm), rec["risk_map"], np.nan)
        im = ax.imshow(rm, origin="upper", extent=(-0.5, n - 0.5, n - 0.5, -0.5), cmap="Reds", alpha=0.5,
                       vmin=np.nanpercentile(rm, 50), vmax=np.nanmax(rm), interpolation="nearest")
    if show_zones:
        for name, cells in rec["zones"].items():
            rs, cs = [c[0] for c in cells], [c[1] for c in cells]
            ax.add_patch(Rectangle((min(cs) - 0.5, min(rs) - 0.5), max(cs) - min(cs) + 1, max(rs) - min(rs) + 1,
                                   fill=False, ec="#c2185b", lw=1.6, ls="--"))
            ax.text(min(cs) - 0.4, min(rs) - 0.7, name, color="#c2185b", fontsize=7)
    for a, b in rec["tunnels"]:
        ax.plot([a[1], b[1]], [a[0], b[0]], color="#6a1b9a", lw=1.2, ls=":", alpha=0.8)
        for p in (a, b):
            ax.plot(p[1], p[0], marker="s", ms=6, mfc="#6a1b9a", mec="white")
    for cell in f["blocked"]:
        ax.add_patch(Rectangle((cell[1] - 0.5, cell[0] - 0.5), 1, 1, fc="black", alpha=0.85))
        ax.plot(cell[1], cell[0], "x", color="red", ms=6)
    if show_parcels:
        delivered = set()
        for p in rec["parcels"]:
            gone = p["result_slot"] is not None and k >= len(frames) - 1
            ax.plot(p["loc"][1], p["loc"][0], marker="o", ms=4.5, mfc=CLASS_COLOR[p["cls"]], mec="white", mew=0.4,
                    alpha=0.35 if gone else 0.95)
    if trails:
        for vid in range(len(rec["bases"])):
            xs = [fr["veh"][vid] for fr in frames[:k + 1] if fr["veh"][vid] is not None]
            if len(xs) > 1:
                ax.plot([p[1] for p in xs], [p[0] for p in xs], color=VEH_COLOR[vid % 4], lw=1.1, alpha=0.7)
        rx = [fr["rival"] for fr in frames[max(0, k - 40):k + 1]]
        if len(rx) > 1:
            ax.plot([p[1] for p in rx], [p[0] for p in rx], color="black", lw=1.0, alpha=0.5)
    for vid, b in enumerate(rec["bases"]):
        ax.plot(b[1], b[0], marker="*", ms=11, mfc="gold", mec="black", mew=0.6)
    for vid, p in enumerate(f["veh"]):
        if p is None:
            continue
        ax.plot(p[1], p[0], marker="s", ms=9, mfc=VEH_COLOR[vid % 4], mec="black", mew=0.8)
        ax.text(p[1] + 0.6, p[0] - 0.6, f"V{vid}", fontsize=8, weight="bold", color=VEH_COLOR[vid % 4])
    ax.plot(f["rival"][1], f["rival"][0], marker="X", ms=12, mfc="black", mec="red", mew=1.2)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(0, n, 5))
    ax.set_yticks(range(0, n, 5))
    ax.tick_params(labelsize=7)
    ax.set_title(f"{rec['cfg']}  day {rec['day']}  (rain={rec['weather']}, rush={rec['rush']})   step {k}/{len(frames) - 1}   "
                 f"interceptions {f['int']}   parcels done {f['done']}/{len(rec['parcels'])}", fontsize=9)
    legend = [Line2D([0], [0], marker="s", ls="", mfc=VEH_COLOR[i % 4], mec="black", label=f"vehicle {i}")
              for i in range(len(rec["bases"]))]
    legend += [Line2D([0], [0], marker="X", ls="", mfc="black", mec="red", label="rival"),
               Line2D([0], [0], marker="*", ls="", mfc="gold", mec="black", label="depot")]
    legend += [Line2D([0], [0], marker="o", ls="", mfc=c, mec="white", label=cl) for cl, c in CLASS_COLOR.items()]
    legend += [Line2D([0], [0], marker="s", ls="", mfc=c, mec="none", label=TERRAIN_NAME[v]) for v, c in TERRAIN_COL.items()]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
    return fig


def draw_schedule(rec, grid):
    """Parcels per (vehicle, slot): number in the cell, colour by parcel classes in it."""
    nv, ns = len(grid), len(grid[0])
    fig, ax = plt.subplots(figsize=(6.5, 2.2 + 0.25 * nv))
    cnt = np.array([[len(grid[v][s]) for s in range(ns)] for v in range(nv)])
    ax.imshow(cnt, cmap="Blues", vmin=0, vmax=max(rec["cap"], cnt.max()), aspect="auto")
    cls = {p["id"]: p["cls"] for p in rec["parcels"]}
    for v in range(nv):
        for s in range(ns):
            ids = grid[v][s]
            if ids:
                txt = str(len(ids)) + ("\n" + "".join(c[0].upper() for c in sorted({cls[i] for i in ids})) if len(ids) else "")
                ax.text(s, v, txt, ha="center", va="center", fontsize=8,
                        color="white" if cnt[v, s] > rec["cap"] / 2 else "black")
    ax.set_xticks(range(ns))
    ax.set_xticklabels([f"slot {s}" for s in range(ns)], fontsize=8)
    ax.set_yticks(range(nv))
    ax.set_yticklabels([f"V{v}: " + "/".join(c[:3] for c in rec["caps"][v]) for v in range(nv)], fontsize=8)
    ax.set_title(f"Initial CSP schedule (parcels per vehicle and slot, capacity {rec['cap']};  S=standard F=fragile H=hazmat)", fontsize=9)
    fig.tight_layout()
    return fig


def draw_progress(rec, vertical=False):
    """Interceptions, parcels delivered and rival-vehicle distance over the steps of the day."""
    fr = rec["frames"]
    xs = list(range(len(fr)))
    fig, axs = plt.subplots(3, 1, figsize=(4.6, 4.2), sharex=True) if vertical else plt.subplots(1, 3, figsize=(11, 2.8))
    axs[0].plot(xs, [f["done"] for f in fr], color="#2ca02c")
    axs[0].set_title("parcels delivered", fontsize=9)
    axs[1].step(xs, [f["int"] for f in fr], color="#d62728")
    axs[1].set_title("rival interceptions", fontsize=9)
    dist = []
    for f in fr:
        ds = [abs(p[0] - f["rival"][0]) + abs(p[1] - f["rival"][1]) for p in f["veh"] if p is not None]
        dist.append(min(ds) if ds else np.nan)
    axs[2].plot(xs, dist, color="black", lw=0.9)
    axs[2].set_title("distance rival to nearest vehicle", fontsize=9)
    ev = [i for i, f in enumerate(fr) if f["note"].startswith("EVENT")]
    for a in axs:
        a.tick_params(labelsize=7)
        a.set_xlabel("step", fontsize=8)
        for i in ev:
            a.axvline(i, color="#c2185b", ls="--", lw=0.8)
    fig.tight_layout()
    return fig
