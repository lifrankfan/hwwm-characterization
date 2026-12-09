#!/usr/bin/env python3
"""Per-decision wall-clock accounting from an nsys sqlite.

Decision window = host NVTX range(s) given by a SQL LIKE pattern (one per decision),
or the span of all NVTX ranges when pattern is 'ALL',
or 'FROM:<glob>' = from the first range matching <glob> to the last NVTX end.
GPU work is attributed to a decision via its launching CUDA runtime call
(correlationId), so GPU timestamps are never compared to host ranges directly
except to clip the busy union to [window start, max(window end, last GPU end)].

Usage: python -I wallclock_breakdown.py <sqlite> <nvtx LIKE pattern | ALL>
Prints per-decision averages: wall ms, kernel ms, copy ms (memcpy+memset), idle ms.
"""
import sqlite3, sys

def union_len(iv):
    iv = sorted(iv); tot = 0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None: tot += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    if cs is not None: tot += ce - cs
    return tot

def main(path, pat):
    c = sqlite3.connect(path)
    cols = [r[1] for r in c.execute("pragma table_info(NVTX_EVENTS)")]
    txt = "coalesce(n.text, s.value)" if "textId" in cols else "n.text"
    nv = c.execute(f"select n.start, n.end, {txt} from NVTX_EVENTS n left join StringIds s "
                   f"on n.textId=s.id where n.end is not null").fetchall()
    import fnmatch
    if pat == "ALL":
        wins = [(min(s for s, _, _ in nv), max(e for _, e, _ in nv))]
    elif pat.startswith("FROM:"):
        # one decision: from the start of the first range matching the glob to the last NVTX end
        st = min(s for s, _, t in nv if t and fnmatch.fnmatch(t, pat[5:]))
        wins = [(st, max(e for _, e, _ in nv))]
    else:
        import fnmatch
        wins = sorted((s, e) for s, e, t in nv if t and fnmatch.fnmatch(t, pat))
    rt = dict(c.execute("select correlationId, start from CUPTI_ACTIVITY_KIND_RUNTIME"))
    acts = []
    for tb, kind in (("CUPTI_ACTIVITY_KIND_KERNEL", "k"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "c"),
                     ("CUPTI_ACTIVITY_KIND_MEMSET", "c")):
        for s, e, cid in c.execute(f"select start, end, correlationId from {tb}"):
            acts.append((s, e, kind, rt.get(cid)))
    tot = dict(wall=0, k=0, c=0, busy=0, idle=0)
    for ws, we in wins:
        mine = [(s, e, k) for s, e, k, l in acts if l is not None and ws <= l <= we]
        end = max([we] + [e for _, e, _ in mine])
        wall = end - ws
        busy = union_len([(max(s, ws), e) for s, e, _ in mine])
        tot["wall"] += wall; tot["busy"] += busy; tot["idle"] += wall - busy
        tot["k"] += sum(e - s for s, e, k in mine if k == "k")
        tot["c"] += sum(e - s for s, e, k in mine if k == "c")
    n = len(wins)
    return {k: v / n / 1e6 for k, v in tot.items()} | {"n": n}


def report(path, pat):
    tot = main(path, pat); n = tot.pop("n")
    tot = {k: v * 1e6 * n for k, v in tot.items()}
    print(f"{path}: decisions={n} (pattern {pat})")
    for key in ("wall", "k", "c", "busy", "idle"):
        print(f"  {key:5s} {tot[key]/n/1e6:10.3f} ms/decision  ({100*tot[key]/tot['wall']:.2f}% of wall)")

if __name__ == "__main__":
    report(sys.argv[1], sys.argv[2])
