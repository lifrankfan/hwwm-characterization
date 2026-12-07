"""Generate the Section 3 planning-pipeline figure (DINO-WM vs TD-MPC2)."""
import sys, html
OUT = sys.argv[1]
W, H = 3000, 1560
SANS = "Inter, Helvetica, Arial, sans-serif"
MONO = "'DejaVu Sans Mono', Menlo, Consolas, monospace"
FAM = {  # fill, stroke, badge
    'enc': ('#DCE8F7', '#2F6DB5'), 'roll': ('#FDE6CF', '#D2691E'),
    'score': ('#ECE0F7', '#7B4BB0'), 'cem': ('#DDF1DE', '#2F8A3E'),
    'io': ('#EEEEEE', '#7A7A7A')}
RED = '#C62828'; INK = '#1F2328'; GRAY = '#666B73'
o = []
def t(x, y, s, size=24, w='normal', fill=INK, anchor='start', font=SANS, extra=''):
    o.append(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{w}" '
             f'fill="{fill}" text-anchor="{anchor}" {extra}>{html.escape(s)}</text>')
def rect(x, y, w, h, fill, stroke, sw=3, rx=14, dash=None, extra=''):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
             f'stroke="{stroke}" stroke-width="{sw}"{d} {extra}/>')
def arrow(x1, y1, x2, y2, color='#555', sw=3):
    o.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#ah)"/>')

def box(x, y, w, h, fam, name, lines, calls, once=False, deck=0, step=6, nsize=32, msize=20, badge=None):
    fill, stroke = FAM[fam]
    if not once:
        for i in range(deck - 1, 0, -1):
            rect(x + i * step, y - i * step, w, h, fill, stroke, sw=1.6, rx=12)
    rect(x, y, w, h, fill if not once else '#FFFFFF', stroke, sw=3.2 if not once else 3, rx=12,
         dash='12 8' if once else None)
    cx = x + w / 2
    t(cx, y + h * 0.36, name, nsize, 'bold', INK, 'middle')
    yy = y + h * 0.36 + msize * 1.5
    for ln in lines:
        mono = ln.startswith('`')
        t(cx, yy, ln.strip('`'), msize if mono else msize, 'normal', GRAY, 'middle', MONO if mono else SANS)
        yy += msize * 1.35
    lab = badge or f'×{calls}'
    bw = 18 + 15 * len(lab)
    bx, by = x + w - bw + 10 + (deck - 1) * step * (0 if once else 1), y - 16 - (deck - 1) * step * (0 if once else 1)
    rect(bx, by, bw, 36, stroke, '#FFFFFF', sw=2, rx=18)
    t(bx + bw / 2, by + 26, lab, 24, 'bold', '#FFFFFF', 'middle')

o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
o.append('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         '<path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker>'
         f'<marker id="ahr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{RED}"/></marker>'
         '<marker id="ahl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#3A3F47"/></marker></defs>')
o.append(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

# columns: (x, w, header, family)
C = dict(obs=(60, 160, 'Observation', 'io'), enc=(270, 230, 'Encode', 'enc'),
         samp=(550, 280, 'Sample candidates', 'cem'), roll=(880, 1240, 'Roll out', 'roll'),
         score=(2170, 290, 'Score', 'score'), refit=(2510, 200, 'Refit', 'cem'),
         act=(2760, 160, 'Action', 'io'))
def cx(k): return C[k][0] + C[k][1] / 2

# loop band + header
rect(535, 150, 2190, 1080, '#F5F6FA', '#D9DCE3', sw=2, rx=26)
t(60, 58, 'One planning decision, two world models', 44, 'bold')
t(60, 98, 'Same planning loop, columns aligned: compare straight down', 26, 'normal', GRAY)
for k, (x, w, hd, fam) in C.items():
    t(x + w / 2, 205, hd, 27, 'bold', '#3A3F47', 'middle')
    o.append(f'<rect x="{x + w/2 - 45}" y="216" width="90" height="7" rx="3.5" fill="{FAM[fam][1]}"/>')
# loop arc refit -> sample
x1, x2 = cx('refit'), cx('samp')
o.append(f'<path d="M{x1},172 C{x1},92 {x2},92 {x2},170" fill="none" stroke="#3A3F47" stroke-width="4" marker-end="url(#ahl)"/>')
o.append(f'<rect x="{(x1+x2)/2-150}" y="92" width="300" height="44" rx="22" fill="#3A3F47"/>')
t((x1 + x2) / 2, 123, '× I iterations', 28, 'bold', '#FFFFFF', 'middle')

def flow(boxes, yc):
    for (a, b) in zip(boxes, boxes[1:]):
        arrow(a[0] + a[1] + 6, yc, b[0] - 8, yc)

# ---------------- DINO-WM ----------------
t(60, 290, 'DINO-WM', 42, 'bold'); t(290, 290, 'image goals · 52M params · ViT predictor', 26, 'normal', GRAY)
Y, Hh = 370, 230; yc = Y + Hh / 2
bx = {}
def place(k, w, off=None):
    x = C[k][0] + (C[k][1] - w) / 2 if off is None else C[k][0] + off
    return x
b_obs = (place('obs', 150), 150); box(*b_obs[:1], Y + 45, 150, 140, 'io', 'Observation', ['`[1,3,224,224]', 'CPU → GPU'], 1, once=True, nsize=21, msize=16)
b_goal = (place('enc', 220), 220); box(b_goal[0], Y, 220, Hh, 'enc', 'Goal encode', ['`[1,3,224,224]', '→ ViT-S/14'], 1, once=True)
b_samp = (place('samp', 180), 180); box(b_samp[0], Y, 180, Hh, 'cem', 'Sample', ['`N = 64', 'drawn on CPU'], 3, deck=3)
b_hist = (880, 300); box(880, Y, 300, Hh, 'enc', 'History encode', ['`[64×3 frames,', '`3,196,196]', '→ 196 patches × 384'], 3, deck=3)
b_pred = (1220, 880)
fill, stroke = FAM['roll']
for i in range(8, 0, -1):
    rect(1220 + i * 6, Y - i * 6, 880, Hh, fill, stroke, sw=1.6, rx=12)
rect(1220, Y, 880, Hh, fill, stroke, sw=3.2, rx=12)
t(1250, Y + 62, 'Predictor', 38, 'bold')
t(1250, Y + 102, '[64, 588 tokens, 404]', 22, 'normal', GRAY, font=MONO)
t(1250, Y + 140, '6-layer ViT · 16 heads', 22, 'normal', GRAY)
t(1250, Y + 172, '9 dependent calls', 22, 'normal', GRAY)
t(1250, Y + 202, '(I × 3 windows)', 22, 'normal', GRAY)
ix, iy, iw, ih = 1610, Y + 22, 460, 186
rect(ix, iy, iw, ih, '#FFFFFF', stroke, sw=2, rx=10, dash='6 5')
t(ix + 18, iy + 34, 'inside each layer', 20, 'bold', '#9A4A0F')
t(ix + 18, iy + 72, 'QKV [588×404]·[404×3072]', 20, 'normal', INK, font=MONO)
t(ix + 40, iy + 100, '↓', 22, 'bold', GRAY)
t(ix + 18, iy + 130, 'scores [64,16,588,588]', 20, 'normal', INK, font=MONO)
t(ix + 18, iy + 166, '= 1.4 GB per layer', 24, 'bold', RED)
rect(1220 + 880 - 64 + 48, Y - 16 - 48, 64, 36, stroke, '#FFFFFF', sw=2, rx=18)
t(1220 + 880 - 32 + 48, Y - 16 - 48 + 26, '×9', 24, 'bold', '#FFFFFF', 'middle')
b_score = (place('score', 190), 190); box(b_score[0], Y, 190, Hh, 'score', 'Score', ['latent distance', 'to goal'], 3, deck=3)
b_refit = (place('refit', 180), 180); box(b_refit[0], Y, 180, Hh, 'cem', 'CEM refit', ['top-8 of 64'], 3, deck=3)
b_act = (place('act', 150), 150); box(b_act[0], Y + 45, 150, 140, 'io', 'Action', ['GPU → CPU'], 1, once=True, nsize=24, msize=17)
flow([b_obs, b_goal, b_samp, b_hist, b_pred, b_score, b_refit, b_act], yc)
# red callout
rect(1150, 246, 760, 56, '#FFFFFF', RED, sw=3, rx=10)
t(1530, 284, 'Bottleneck: redundant encoding + 1.4 GB attention', 26, 'bold', RED, 'middle')
o.append(f'<path d="M1170,302 C1100,315 1060,320 1040,{Y-20}" fill="none" stroke="{RED}" stroke-width="3" marker-end="url(#ahr)"/>')
t(1030, Y + Hh + 40, 'same 3 frames re-encoded every iteration', 21, 'bold', RED, 'middle')
o.append(f'<path d="M1910,274 C1990,280 1990,330 1960,{iy-4}" fill="none" stroke="{RED}" stroke-width="3" marker-end="url(#ahr)"/>')
t(60, Y + Hh + 100, '52M params  ·  0.84 s (H200) / 3.1 s (A40) per decision  ·  4 GiB peak  ·  GPU pinned at ~367 W†', 27, 'bold', '#3A3F47')

# ---------------- TD-MPC2 ----------------
Y2 = 925; Hs = 135; yc2 = Y2 + Hs / 2
t(60, 790, 'TD-MPC2', 42, 'bold'); t(285, 790, 'state input · 5M params · MLP world model', 26, 'normal', GRAY)
rect(560, 812, 1800, 54, '#FFFFFF', RED, sw=3, rx=10)
t(1460, 849, 'Bottleneck: launch-bound · 1,147 kernel launches per decision; GPU mostly idle between them', 26, 'bold', RED, 'middle')
kw = dict(nsize=25, msize=18)
s_obs = (place('obs', 150), 150); box(s_obs[0], Y2 + 10, 150, 115, 'io', 'Observation', ['`[1,17]', 'CPU → GPU'], 1, once=True, nsize=21, msize=16)
s_enc = (place('enc', 190), 190); box(s_enc[0], Y2, 190, Hs, 'enc', 'Encode', ['`[1,17] → 512'], 1, once=True, **kw)
s_prop = (place('samp', 262), 262); box(s_prop[0], Y2, 262, Hs, 'roll', 'Proposals', ['`actor [24,512] ×5', '`dyn [24,512+6] ×4'], 9, once=True, badge='×5+4', **kw)
s_roll = (C['roll'][0] + 60, 290); box(s_roll[0], Y2, 290, Hs, 'roll', 'Candidate rollout', ['dynamics + reward', '`[64,512+6]'], 15, deck=15, step=4, **kw)
s_val = (place('score', 275), 275); box(s_val[0], Y2, 275, Hs, 'score', 'Terminal value', ['actor + 5-net Q', '`(5,64,518)·(5,518,512)'], 3, deck=3, nsize=25, msize=16)
s_cem = (place('refit', 175), 175); box(s_cem[0], Y2, 175, Hs, 'cem', 'CEM update', ['elites'], 3, deck=3, **kw)
s_act = (place('act', 150), 150); box(s_act[0], Y2 + 10, 150, 115, 'io', 'Action', ['GPU → CPU'], 1, once=True, nsize=22, msize=16)
flow([s_obs, s_enc, s_prop, s_roll, s_val, s_cem, s_act], yc2)
t(C['roll'][0] + 60 + 290 + 70, yc2 - 16, '15 dependent steps (I × H), each a handful of tiny kernels', 21, 'normal', GRAY)
t(60, 1150, '5M params  ·  17.6 ms eager → 3.5 ms with CUDA graph (A40)  ·  42 MiB peak', 27, 'bold', '#3A3F47')

# ---------------- legend ----------------
o.append('<line x1="60" y1="1265" x2="2940" y2="1265" stroke="#D9DCE3" stroke-width="2"/>')
t(60, 1315, 'N = 64 candidates, H = 5 horizon, I = 3 iterations; ×k = calls per decision.', 28, 'bold')
lx, ly = 60, 1350
for fam, lab in [('enc', 'encoding'), ('roll', 'rollout'), ('score', 'scoring'), ('cem', 'CEM update'), ('io', 'CPU ↔ GPU')]:
    rect(lx, ly, 34, 34, FAM[fam][0], FAM[fam][1], sw=2.5, rx=6); t(lx + 46, ly + 26, lab, 24); lx += 70 + 13 * len(lab) + 30
lx += 30
rect(lx, ly, 52, 34, '#FFFFFF', '#555', sw=2.5, rx=6, dash='8 6'); t(lx + 64, ly + 26, 'once per decision', 24); lx += 300
for i in (2, 1, 0):
    rect(lx + i * 5, ly - i * 5, 52, 34, '#F2F2F2', '#555', sw=1.8 if i else 2.5, rx=6)
t(lx + 76, ly + 26, 'repeated (deck depth = calls)', 24); lx += 440
o.append(f'<rect x="{lx}" y="{ly+8}" width="30" height="20" rx="4" fill="#CCC"/><rect x="{lx+40}" y="{ly+8}" width="90" height="20" rx="4" fill="#CCC"/>')
t(lx + 144, ly + 26, 'box width ≈ share of GPU time', 24)
t(60, 1440, "Shapes, call counts, latency and peak memory: Li's measured stage maps and study results (architecture-lifan3; A40 unless noted; FP32).", 21, 'normal', GRAY)
t(60, 1472, 'DINO-WM widths from A40 Nsight GPU time (predictor 83%, history encode 15%, everything else under 2%). TD-MPC2 widths approximate (launch-bound, so GPU time is a poor proxy).', 21, 'normal', GRAY)
t(60, 1504, '† Power is from the A100 sweep at N = 300, I = 30 (mean in-call 346–379 W), not the A40 baseline; A40 power limit is 300 W.', 21, 'normal', GRAY)
o.append('</svg>')
open(OUT, 'w').write('\n'.join(o))
