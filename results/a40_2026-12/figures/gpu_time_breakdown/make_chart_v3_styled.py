#!/usr/bin/env python3
"""Restyle of the measured GPU-time compute/memory chart (data unchanged).

Reads gpu_time_breakdown_data.csv (written by make_chart_v2.py from the
Nsight Compute / Nsight Systems measurements) and redraws it in the muted
palette of the original 2-bar figure.

Usage: python make_chart_v3_styled.py <gpu_time_breakdown_data.csv> <outdir>
"""
import csv
import os
import sys
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.family"] = ["Liberation Sans", "Arial", "DejaVu Sans"]
plt.rcParams["hatch.linewidth"] = 0.8

RIDGE = 39.5
STAGES = ["Encoder", "Dynamics / predictor", "Reward + value heads",
          "Policy prior", "Planner overhead"]
COLORS = {
    "Encoder": "#dae1f7",
    "Dynamics / predictor": "#7086ad",
    "Reward + value heads": "#f4a35c",
    "Policy prior": "#a9dbdb",
    "Planner overhead": "#d6d6d6",
}
DARK_FILL = {"Dynamics / predictor"}          # white text on these
MODEL_COLOR = {"DINO-WM": "#4c669b", "TD-MPC2": "#c4691f"}
EDGE = "#333333"
MIN_LABEL = 2.5  # % of total; smaller segments are left unlabeled


def load(path):
    data = OrderedDict()
    with open(path) as f:
        for r in csv.DictReader(f):
            d = data.setdefault(r["model"], {"compute": {}, "memory": {}})
            d[r["bound"]][r["stage"]] = float(r["gpu_time_ms_per_decision"])
    return data


def split_label(full):
    # "DINO-WM · PushT (N64 · I3 · H3)" -> model, workload, settings
    head, settings = full.rsplit(" (", 1)
    settings = settings.rstrip(")").replace(" · ", " ")
    model, workload = head.split(" · ", 1)
    return model, workload, settings


def bracket(ax, x0, x1, y, text):
    h = 0.06
    ax.plot([x0, x0, x1, x1], [y + h, y, y, y + h], color="#555555",
            lw=1.3, clip_on=False, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y - 0.04, text, ha="center", va="bottom",
            fontsize=12.5, color="#333333")


def main(csv_path, outdir):
    data = load(csv_path)
    n = len(data)
    fig, ax = plt.subplots(figsize=(14, 0.95 * n + 1.2))
    bar_h = 0.40
    rows = []
    for i, (label, d) in enumerate(data.items()):
        y = i
        total = sum(d["compute"].values()) + sum(d["memory"].values())
        x = 0.0
        comp_pct = 100 * sum(d["compute"].values()) / total
        for bound in ("compute", "memory"):
            for s in STAGES:
                pct = 100 * d[bound].get(s, 0.0) / total
                if pct <= 0:
                    continue
                mem = bound == "memory"
                ax.barh(y, pct, left=x, height=bar_h, color=COLORS[s],
                        edgecolor=EDGE if mem else "white",
                        linewidth=0.8 if mem else 1.0,
                        hatch="////" if mem else None)
                if pct >= MIN_LABEL:
                    txt = f"{pct:.0f}%"
                    if mem:
                        ax.text(x + pct / 2, y, txt, ha="center", va="center",
                                fontsize=13, fontweight="bold", color="#222222",
                                bbox=dict(boxstyle="square,pad=0.15",
                                          fc="white", ec="none", alpha=0.85))
                    else:
                        ax.text(x + pct / 2, y, txt, ha="center", va="center",
                                fontsize=13, fontweight="bold",
                                color="white" if s in DARK_FILL else "#222222")
                x += pct
        # bar outline for the memory-side block
        top = y - bar_h / 2 - 0.07
        bracket(ax, 0.3, comp_pct - 0.3, top, f"Compute-side {comp_pct:.1f}%")
        bracket(ax, comp_pct + 0.3, 99.7, top,
                f"Memory-side {100 - comp_pct:.1f}%")
        rows.append((y, label))

    ax.set_ylim(n - 0.62, -0.78)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    for y, label in rows:
        model, workload, settings = split_label(label)
        ax.text(-1.5, y - 0.11, model, ha="right", va="center", fontsize=16,
                fontweight="bold", color=MODEL_COLOR.get(model, "#333333"),
                transform=ax.transData)
        ax.text(-1.5, y + 0.17, f"{workload} · {settings}", ha="right",
                va="center", fontsize=12.5, color="#666666")
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=13)
    ax.set_xlabel("Share of GPU kernel time per decision", fontsize=14)
    ax.xaxis.grid(True, color="#e6e6e6", lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(axis="x", colors="#333333", length=0)

    handles = [Patch(fc=COLORS[s], ec="none", label=s) for s in STAGES]
    handles.append(Patch(fc="white", ec=EDGE, hatch="////",
                         label=f"Memory-side (AI < {RIDGE} FLOP/B)"))
    order = [0, 1, 2, 3, 4, 5]
    ax.legend([handles[k] for k in order], [handles[k].get_label() for k in order],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False, fontsize=13, handlelength=2.2,
              columnspacing=2.2)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(outdir, f"gpu_time_breakdown.{ext}"),
                    dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
