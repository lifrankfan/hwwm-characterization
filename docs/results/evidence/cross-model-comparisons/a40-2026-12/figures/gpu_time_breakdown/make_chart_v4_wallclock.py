#!/usr/bin/env python3
"""Wall-clock version of the stage breakdown (measured data only).

Stage segments: per-stage kernel ms/decision with compute/memory split, from
gpu_time_breakdown_data.csv (Nsight Compute AI vs ridge, native kernel time).
Device copies and GPU idle: from the Nsight Systems timeline of the same
configuration, per decision (wallclock_breakdown.py).
Each bar is 100% of the decision's wall-clock time.

Usage: python -I make_chart_v4_wallclock.py <data.csv> <wallclock_breakdown.py>
          <sqlite1> <pattern1> ... <sqlite4> <pattern4> <outdir>
(sqlite order must match model order in data.csv)
"""
import csv, importlib.util, os, sys
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
plt.rcParams["hatch.linewidth"] = 0.8

RIDGE = 39.5
STAGES = ["Encoder", "Dynamics / predictor", "Reward + value heads",
          "Policy prior", "Planner overhead"]
COLORS = {"Encoder": "#dae1f7", "Dynamics / predictor": "#7086ad",
          "Reward + value heads": "#f4a35c", "Policy prior": "#a9dbdb",
          "Planner overhead": "#d6d6d6"}
COPY_COLOR = "#c9a3b5"
IDLE_COLOR = "#f4f4f4"
DARK_FILL = {"Dynamics / predictor"}
MODEL_COLOR = {"DINO-WM": "#4c669b", "TD-MPC2": "#c4691f"}
EDGE = "#333333"
MIN_LABEL = 2.5


def load(path):
    data = OrderedDict()
    with open(path) as f:
        for r in csv.DictReader(f):
            d = data.setdefault(r["model"], {"compute": {}, "memory": {}})
            d[r["bound"]][r["stage"]] = float(r["gpu_time_ms_per_decision"])
    return data


def split_label(full):
    head, settings = full.rsplit(" (", 1)
    model, workload = head.split(" · ", 1)
    return model, workload, settings.rstrip(")").replace(" · ", " ")


def bracket(ax, x0, x1, y, text):
    if x1 - x0 < 1.0:
        return
    h = 0.06
    ax.plot([x0, x0, x1, x1], [y + h, y, y, y + h], color="#555555",
            lw=1.3, clip_on=False, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y - 0.04, text, ha="center", va="bottom",
            fontsize=12 if x1 - x0 >= 14 else 10.5, color="#333333")


def seg(ax, y, x, w, h, color, hatch, txt_dark):
    ax.barh(y, w, left=x, height=h, color=color,
            edgecolor=EDGE if hatch else "white",
            linewidth=0.8 if hatch else 1.0, hatch="////" if hatch else None)
    if w >= MIN_LABEL:
        kw = dict(ha="center", va="center", fontsize=13, fontweight="bold")
        if hatch:
            ax.text(x + w / 2, y, f"{w:.0f}%", color="#222222",
                    bbox=dict(boxstyle="square,pad=0.15", fc="white",
                              ec="none", alpha=0.85), **kw)
        else:
            ax.text(x + w / 2, y, f"{w:.0f}%",
                    color="white" if txt_dark else "#222222", **kw)


def main():
    a = sys.argv[1:]
    data = load(a[0])
    spec = importlib.util.spec_from_file_location("wb", a[1])
    wb = importlib.util.module_from_spec(spec); spec.loader.exec_module(wb)
    pairs = list(zip(a[2:-1:2], a[3:-1:2])); outdir = a[-1]
    assert len(pairs) == len(data), "need one sqlite/pattern per model"
    n = len(data)
    fig, ax = plt.subplots(figsize=(14, 0.95 * n + 1.2))
    bar_h = 0.40
    out_rows = []
    for i, ((label, d), (sq, pat)) in enumerate(zip(data.items(), pairs)):
        w = wb.main(sq, pat)
        wall = w["wall"]
        k_chart = sum(d["compute"].values()) + sum(d["memory"].values())
        print(f"{label}: wall {wall:.3f} ms, nsys kernel {w['k']:.3f} ms, "
              f"chart kernel {k_chart:.3f} ms (diff {100*(k_chart/w['k']-1):+.2f}%), "
              f"copies {w['c']:.3f} ms, idle {w['idle']:.3f} ms")
        # scale chart stage ms to the nsys kernel time of this window so the bar sums to 100%
        scale = w["k"] / k_chart
        x = 0.0
        comp = 0.0
        for s in STAGES:
            p = 100 * d["compute"].get(s, 0) * scale / wall
            if p > 0:
                seg(ax, i, x, p, bar_h, COLORS[s], False, s in DARK_FILL); x += p; comp += p
        mem0 = x
        for s in STAGES:
            p = 100 * d["memory"].get(s, 0) * scale / wall
            if p > 0:
                seg(ax, i, x, p, bar_h, COLORS[s], True, False); x += p
        pc = 100 * w["c"] / wall
        seg(ax, i, x, pc, bar_h, COPY_COLOR, True, False); x += pc
        mem = x - mem0
        pi = 100 - x
        ax.barh(i, pi, left=x, height=bar_h, color=IDLE_COLOR,
                edgecolor="#9a9a9a", linewidth=0.8)
        if pi >= MIN_LABEL:
            ax.text(x + pi / 2, i, f"{pi:.0f}%", ha="center", va="center",
                    fontsize=13, fontweight="bold", color="#555555")
        top = i - bar_h / 2 - 0.07
        bracket(ax, 0.3, comp - 0.3, top, f"Compute {comp:.1f}%")
        bracket(ax, comp + 0.3, comp + mem - 0.3, top, f"Memory {mem:.1f}%")
        bracket(ax, comp + mem + 0.3, 99.7, top, f"GPU idle {pi:.1f}%")
        out_rows.append(dict(model=label, wall_ms=wall, compute_pct=comp,
                             memory_pct_incl_copies=mem, copies_pct=pc,
                             gpu_idle_pct=pi, nsys_kernel_ms=w["k"],
                             chart_kernel_ms=k_chart, copies_ms=w["c"],
                             idle_ms=w["idle"], decisions_in_trace=w["n"],
                             nsys_trace=sq, nvtx_window=pat))
        model, workload, settings = split_label(label)
        ax.text(-1.5, i - 0.11, model, ha="right", va="center", fontsize=16,
                fontweight="bold", color=MODEL_COLOR.get(model, "#333333"))
        ax.text(-1.5, i + 0.17, f"{workload} · {settings}", ha="right",
                va="center", fontsize=12.5, color="#666666")
    ax.set_ylim(n - 0.62, -0.78); ax.set_xlim(0, 100); ax.set_yticks([])
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=13)
    ax.set_xlabel("Share of wall-clock time per decision", fontsize=14)
    ax.xaxis.grid(True, color="#e6e6e6", lw=1); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(axis="x", colors="#333333", length=0)
    handles = [Patch(fc=COLORS[s], ec="none", label=s) for s in STAGES]
    handles += [Patch(fc=COPY_COLOR, ec=EDGE, hatch="////", label="Device copies (D2D memcpy)"),
                Patch(fc=IDLE_COLOR, ec="#9a9a9a", label="GPU idle (CPU/launch overhead)"),
                Patch(fc="white", ec=EDGE, hatch="////",
                      label=f"Memory-side (AI < {RIDGE} FLOP/B)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=4, frameon=False, fontsize=12.5, handlelength=2.2,
              columnspacing=1.8)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(outdir, f"wallclock_breakdown.{ext}"),
                    dpi=200, bbox_inches="tight")
    with open(os.path.join(outdir, "wallclock_breakdown_data.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0])); wr.writeheader()
        wr.writerows(out_rows)


if __name__ == "__main__":
    main()
