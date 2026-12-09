"""Stage roofline (A40, strict FP32) for the CS598 HSA poster.

Points: docs/results/hardware_counters.csv (TD-MPC2 Reach-v2 stages, N=256/512/1024;
DINO-WM predictor invocation). Ceilings: mjbove2 reachv2 completion roofs.csv (a40 strict_fp32).
Data are read from git ref origin/tdmpc2-profiling-mjbove2.
"""
import csv, io, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REF = "origin/tdmpc2-profiling-mjbove2"
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def show(path):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{path}"], text=True)

rows = list(csv.DictReader(io.StringIO(show("docs/results/hardware_counters.csv"))))
roofs = {r["device"]: r for r in csv.DictReader(io.StringIO(show(
    "docs/results/sources/tdmpc2-profiling-mjbove2/experiments/tdmpc2/reachv2/2026-10-18-completion/roofs.csv")))}
P = float(roofs["a40"]["compute_flop_s"]) / 1e12          # TFLOP/s
B = float(roofs["a40"]["bandwidth_byte_s"]) / 1e12        # TB/s
ridge = P / B

PLAN = "#f2a600"  # stage-group colours shared with stage_share_latency
STAGES = {
    "Encode observation":  "#257de0",
    "Prepare proposals":   PLAN,
    "Sample candidates":   PLAN,
    "Roll out and score":  "#f47230",
    "Estimate tail":       "#00b894",
    "Update distribution": PLAN,
    "Select action":       PLAN,
}
DINO = "#6a4ce2"  # model colour: violet = DINO-WM
NMARK = {"256": ("o", 230), "512": ("s", 230), "1024": ("^", 300)}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "axes.linewidth": 1.6,
                     "xtick.major.width": 1.4, "ytick.major.width": 1.4,
                     "xtick.major.size": 7, "ytick.major.size": 7, "svg.fonttype": "none",
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(13, 8.6))

x = np.logspace(-2.5, 3, 400)
ax.plot(x, np.minimum(P, B * x), color="#111", lw=3.2, zorder=3)
ax.fill_between(x, np.minimum(P, B * x), 1e-6, color="#f3f4f6", zorder=0)
ax.axvline(ridge, color="#111", lw=1.5, ls=(0, (5, 4)), zorder=2)
ax.text(ridge * 1.1, 0.25, f"ridge\n{ridge:.1f} FLOP/B", fontsize=17, va="center")
ax.text(700, P * 1.18, f"FP32 peak {P:.1f} TFLOP/s", fontsize=17, ha="right")

pts = [r for r in rows if r["task"] == "Reach-v2" and r["gpu"] == "A40" and r["AI_flop_per_byte"]]
for stage, col in STAGES.items():
    s = sorted([r for r in pts if r["stage"] == stage], key=lambda r: int(r["candidates"]))
    xs = [float(r["AI_flop_per_byte"]) for r in s]; ys = [float(r["replay_TFLOPs"]) for r in s]
    ax.plot(xs, ys, color=col, lw=2, alpha=0.7, zorder=4)
    for r, xi, yi in zip(s, xs, ys):
        m, sz = NMARK[r["candidates"]]
        ax.scatter(xi, yi, marker=m, s=sz, color=col, edgecolor="white", lw=1.4, zorder=5)

dino = next(r for r in rows if r["dataset_id"] == "arch-dino-a40-baseline")
dx, dy = float(dino["AI_flop_per_byte"]), float(dino["replay_TFLOPs"])
ax.scatter(dx, dy, marker="*", s=900, color=DINO, edgecolor="#111", lw=1.4, zorder=6)
ax.annotate(f"DINO-WM predictor\n{dy/P*100:.0f}% of FP32 peak", (dx, dy), xytext=(0.9, 14), ha="right", va="center",
            fontsize=17, color=DINO, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=DINO, lw=1.5))

# Stage labels at explicit data positions (x, y, ha)
LBL = {"Encode observation": (0.36, 0.0155, "right"), "Prepare proposals": (8.0, 0.53, "right"),
       "Sample candidates": (4.6, 0.065, "left"), "Roll out and score": (58, 4.6, "left"),
       "Estimate tail": (17, 2.5, "right"), "Update distribution": (0.017, 8.5e-5, "left"),
       "Select action": (0.14, 5.5e-4, "left")}
for stage, col in STAGES.items():
    lx, ly, ha = LBL[stage]
    ax.text(lx, ly, stage, color=col, fontsize=18, fontweight="bold", va="center", ha=ha, zorder=7)

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(5e-3, 1e3); ax.set_ylim(5e-5, 60)
ax.set_xlabel("Arithmetic intensity (FLOP/B, DRAM)")
ax.set_ylabel("Achieved throughput (TFLOP/s)")
ax.grid(True, which="major", color="#d1d5db", lw=0.9, zorder=1)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)

from matplotlib.lines import Line2D
h = [Line2D([], [], marker=NMARK[n][0], ls="", color="#374151", markersize=14, label=f"N = {n}")
     for n in NMARK]
ax.legend(handles=h, title="TD-MPC2 candidates", loc="lower right", fontsize=17, title_fontsize=17,
          frameon=False)
fig.tight_layout()
x0, x1 = 0.03, 0.3
(px0, py0), (px1, py1) = ax.transData.transform([(x0, B * x0), (x1, B * x1)])
ang = np.degrees(np.arctan2(py1 - py0, px1 - px0))
ax.text(0.035, B * 0.035 * 1.8, f"DRAM {B*1000:.0f} GB/s", rotation=ang, rotation_mode="anchor",
        fontsize=17)
for ext in ("svg", "pdf", "png"):
    fig.savefig(OUT / f"stage_roofline.{ext}", dpi=300 if ext == "png" else None)
print("ridge", ridge, "P", P, "B", B)
