"""Poster chart 1: stage share of instrumented planning latency (A40).

100% stacked bars, one per graph-eligible dataset, each segment labeled with
absolute ms. Share = stage_ms / total_ms (instrumented total, NOT clean latency),
per docs/results/RESULTS_DATA.md.

Data: git show origin/tdmpc2-profiling-mjbove2:docs/results/graph_stages.csv
Usage: python3 make_stage_share.py <repo_dir> <out_dir>
"""
import csv, io, os, subprocess, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch

REPO, OUT = sys.argv[1], sys.argv[2]
REF = "origin/tdmpc2-profiling-mjbove2:docs/results/graph_stages.csv"
raw = subprocess.run(["git", "-C", REPO, "show", REF], capture_output=True, text=True, check=True).stdout
rows = list(csv.DictReader(io.StringIO(raw)))

DATASETS = [  # (dataset_id, bar label)
    ("td-reach-a40-n512-i6-h3", "TD-MPC2\nReach-v2"),
    ("cyz4-cheetah-a40-n512-i6-h3", "TD-MPC2\nCheetah-run"),
    ("tyler-a40-dec01-comparison", "DINO-WM\nReach-v3"),
]
# Shared stage groups so the two pipelines are comparable.
GROUP = {
    # encode
    "Encode observation": "Encode", "Encode goal": "Encode", "Encode candidate histories": "Encode",
    # world-model rollout
    "Roll out and score": "World-model rollout", "Predict candidate futures": "World-model rollout",
    # value bootstrap
    "Estimate tail": "Terminal value (Q)",
    # planner (CEM/MPPI bookkeeping)
    "Prepare proposals": "Planner sample/update", "Sample candidates": "Planner sample/update",
    "Update distribution": "Planner sample/update", "Select action": "Planner sample/update",
    "Initialize search": "Planner sample/update", "Score and refit": "Planner sample/update",
    # transfers / host / other
    "Observation H2D": "I/O, host & other", "Action D2H": "I/O, host & other",
    "Prepare inputs": "I/O, host & other", "Return action": "I/O, host & other",
    "Rollout assembly (unresolved split)": "I/O, host & other",
    "Unattributed host/instrumentation": "I/O, host & other",
}
GROUPS = ["Encode", "World-model rollout", "Terminal value (Q)", "Planner sample/update", "I/O, host & other"]
COL = {"Encode": "#257de0", "World-model rollout": "#f47230", "Terminal value (Q)": "#00b894",
       "Planner sample/update": "#f2a600", "I/O, host & other": "#b4b4b4"}
INK = {"Encode": "white", "World-model rollout": "#191919", "Terminal value (Q)": "#191919",
       "Planner sample/update": "#191919", "I/O, host & other": "#191919"}

data, meta, table = [], [], []
for ds, label in DATASETS:
    rs = [r for r in rows if r["dataset_id"] == ds]
    assert rs and all(r["graph_eligible"] == "true" for r in rs), ds
    total = float(rs[0]["total_ms"])
    g = {k: 0.0 for k in GROUPS}
    for r in rs:
        g[GROUP[r["stage"]]] += float(r["stage_ms"])
        table.append([ds, r["stage"], GROUP[r["stage"]], f'{float(r["stage_ms"]):.4f}',
                      f"{total:.4f}", f'{100*float(r["stage_ms"])/total:.3f}'])
    data.append((label, g, total))
    meta.append(rs[0])

# ---------- plot (sized for a 36x48 poster panel; fonts >= 20pt at 1:1) ----------
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(16, 7.2))
H = 0.62
def fmt_ms(v):
    return f"{v:,.0f} ms" if v >= 100 else (f"{v:.1f} ms" if v >= 1 else f"{v:.2f} ms")

for y, (label, g, total) in enumerate(data):
    left = 0.0
    for k in GROUPS:
        share = 100 * g[k] / total
        if share <= 0:
            continue
        gap = 0.25 if share > 0.6 else 0  # 2px-ish surface gap between fills
        ax.add_patch(FancyBboxPatch((left + gap / 2, y - H / 2), max(share - gap, 0.05), H,
                                    boxstyle="round,pad=0,rounding_size=0.35", mutation_aspect=0.02,
                                    fc=COL[k], ec="none"))
        if share >= 7:
            ax.text(left + share / 2, y + 0.02, fmt_ms(g[k]), ha="center", va="bottom",
                    fontsize=22, fontweight="bold", color=INK[k])
            ax.text(left + share / 2, y + 0.04, f"{share:.0f}%", ha="center", va="top",
                    fontsize=19, color=INK[k])
        left += share
    ax.text(101.2, y, f"{total:,.1f} ms" if total < 100 else f"{total:,.0f} ms",
            ha="left", va="center", fontsize=21, fontweight="bold", color="#191919")

# small-segment callouts (segments too narrow for an in-bar label)
for y, (label, g, total) in enumerate(data):
    small = [(k, g[k]) for k in GROUPS if 0 < 100 * g[k] / total < 7]
    if small:
        txt = "   ".join(f"{'I/O & host' if k.startswith('I/O') else k}: {fmt_ms(v)} ({100*v/total:.1f}%)"
                         for k, v in small)
        ax.text(0, y + H / 2 + 0.06, txt, ha="left", va="top", fontsize=15.5, color="#555555")

ax.set_xlim(0, 100); ax.set_ylim(len(data) - 0.35, -0.75)
ax.set_yticks(range(len(data)))
ax.set_yticklabels([d[0] for d in data], fontsize=22, fontweight="bold")
ax.set_xticks(range(0, 101, 20)); ax.set_xticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=19)
ax.tick_params(axis="y", length=0, pad=12); ax.tick_params(axis="x", colors="#555555")
ax.set_xlabel("Share of instrumented per-decision latency (A40, FP32)", fontsize=21, labelpad=10)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#999999")
ax.grid(axis="x", color="#e3e3e3", linewidth=1.0); ax.set_axisbelow(True)
ax.text(101.2, -0.62, "Total", ha="left", va="center", fontsize=19, color="#555555")

ax.legend(handles=[Patch(fc=COL[k], label=k) for k in GROUPS], ncol=5, loc="lower center",
          bbox_to_anchor=(0.47, 1.0), frameon=False, fontsize=17.5, handlelength=1.2,
          handleheight=1.0, columnspacing=1.1, handletextpad=0.5)
fig.text(0.01, 0.015,
         "TD-MPC2: N=512 candidates, 6 iters, horizon 3; total = sum of exclusive CUDA-event intervals incl. H2D/D2H.\n"
         "DINO-WM: N=64, 3 iters, horizon 3; total = synchronized wall time incl. host.\n"
         "Shares divide by the instrumented total, not clean latency (TD-MPC2 clean ≈ 25.5 / 25.7 ms; DINO-WM clean ≈ 3,052 ms).  "
         "Source: docs/results/graph_stages.csv.",
         fontsize=13, color="#666666", ha="left", va="bottom")
fig.subplots_adjust(left=0.165, right=0.885, top=0.86, bottom=0.235)

os.makedirs(OUT, exist_ok=True)
base = os.path.join(OUT, "stage_share_latency")
for ext in ("svg", "pdf"):
    fig.savefig(f"{base}.{ext}")
fig.savefig(f"{base}.png", dpi=300)
with open(f"{base}_data.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset_id", "stage", "group", "stage_ms", "instrumented_total_ms", "share_pct"])
    w.writerows(table)
print("wrote", base)
for label, g, total in data:
    print(label.replace("\n", " "), f"total={total:.2f}", {k: round(100 * v / total, 2) for k, v in g.items()})
