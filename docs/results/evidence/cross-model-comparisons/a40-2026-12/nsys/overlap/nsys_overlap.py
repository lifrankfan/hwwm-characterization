#!/usr/bin/env python3
"""Measure copy/compute and kernel/kernel concurrency from an Nsight Systems sqlite export.

Usage: python -I nsys_overlap.py <capture.sqlite> [label]
Reports, over the window from first to last GPU activity:
  - streams used by kernels, memcpy, memset
  - memcpy time/bytes by direction and host memory kind (pageable vs pinned)
  - fraction of copy time that runs concurrently with any kernel
  - kernel/kernel concurrency (time where >1 kernel is resident)
  - GPU busy vs idle within the window
"""
import sqlite3, sys
from collections import defaultdict

def union(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out

def total(iv): return sum(e - s for s, e in iv)

def intersect_len(a, b_union):
    # a: list of intervals, b_union: sorted disjoint
    import bisect
    starts = [s for s, _ in b_union]; tot = 0
    for s, e in a:
        i = max(bisect.bisect_right(starts, s) - 1, 0)
        while i < len(b_union) and b_union[i][0] < e:
            bs, be = b_union[i]
            tot += max(0, min(e, be) - max(s, bs)); i += 1
    return tot

def multi_cover(iv):
    ev = []
    for s, e in iv: ev += [(s, 1), (e, -1)]
    ev.sort(key=lambda x: (x[0], x[1]))
    depth = 0; last = None; t2 = 0
    for t, d in ev:
        if depth >= 2 and last is not None: t2 += t - last
        depth += d; last = t
    return t2

def enum(c, table):
    try: return {r[0]: r[1] for r in c.execute(f"select id, name from {table}")}
    except Exception: return {}

def main(path, label):
    c = sqlite3.connect(path)
    K = c.execute("select start, end, streamId from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    M = c.execute("select start, end, streamId, copyKind, srcKind, dstKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
    S = c.execute("select start, end, streamId from CUPTI_ACTIVITY_KIND_MEMSET").fetchall()
    ck = enum(c, "ENUM_CUDA_MEMCPY_OPER"); mk = enum(c, "ENUM_CUDA_MEM_KIND")
    allr = [(s, e) for s, e, *_ in K + M + S]
    w0 = min(s for s, _ in allr); w1 = max(e for _, e in allr); win = w1 - w0
    ku = union([(s, e) for s, e, _ in K])
    print(f"=== {label}: {path}")
    print(f"window {win/1e6:.2f} ms | kernels {len(K)} on streams {sorted({x[2] for x in K})}"
          f" | memcpy {len(M)} on {sorted({x[2] for x in M})} | memset {len(S)} on {sorted({x[2] for x in S})}")
    ksum = sum(e - s for s, e, _ in K)
    print(f"kernel time {ksum/1e6:.3f} ms; kernel/kernel concurrent time {multi_cover([(s,e) for s,e,_ in K])/1e6:.4f} ms")
    by = defaultdict(lambda: [0, 0, 0, []])
    for s, e, st, k, sk, dk, b in M:
        key = (ck.get(k, k), mk.get(sk, sk), mk.get(dk, dk))
        by[key][0] += 1; by[key][1] += e - s; by[key][2] += b; by[key][3].append((s, e))
    mt = sum(e - s for s, e, *_ in M)
    for key, (n, t, b, iv) in sorted(by.items(), key=lambda x: -x[1][1]):
        ov = intersect_len(iv, ku)
        print(f"  memcpy {key}: n={n} time={t/1e6:.3f} ms ({100*t/win:.2f}% of window) bytes={b/1e6:.2f} MB"
              f" overlapped-with-kernels={100*ov/t if t else 0:.1f}%")
    ov_all = intersect_len([(s, e) for s, e, *_ in M], ku)
    st = sum(e - s for s, e, _ in S); ov_s = intersect_len([(s, e) for s, e, _ in S], ku)
    print(f"memcpy total {mt/1e6:.3f} ms ({100*mt/win:.2f}% of window), overlapped {100*ov_all/mt if mt else 0:.1f}%")
    print(f"memset total {st/1e6:.3f} ms ({100*st/win:.2f}% of window), overlapped {100*ov_s/st if st else 0:.1f}%")
    busy = total(union(allr))
    print(f"GPU busy {busy/1e6:.2f} ms = {100*busy/win:.1f}% of window; idle {100*(1-busy/win):.1f}%")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
