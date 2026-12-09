"""TD-MPC2 planning diagram with its own layout (model only, symbolic)."""
import sys, os, math
OUT = sys.argv[1]
W, H = 2420, 1090
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_common import *
header(W, H)

FAMC = {'enc': ('#E3EDF9', '#2F6DB5', '#23497A'), 'dyn': ('#FDEBD8', '#D2691E', '#9A4A0F'),
        'rew': ('#EFE5F9', '#7B4BB0', '#4A2577'), 'pi': ('#DDF3F0', '#238B7F', '#155A53')}

def mlp_card(x, y, w, h, fam, letter, count, shadow=True):
    """MLP network card: node-and-edge glyph, letter badge, parameter count band."""
    fill, mid, dark = FAMC[fam]
    if shadow:
        A(f'<rect x="{x+6}" y="{y+8}" width="{w}" height="{h}" rx="12" fill="#000" opacity="0.10"/>')
    A(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{mid}" stroke-width="2.6"/>')
    band = 24 if count else 0
    if count:
        A(f'<path d="M{x},{y+h-band} L{x+w},{y+h-band} L{x+w},{y+h-12} Q{x+w},{y+h} {x+w-12},{y+h} L{x+12},{y+h} Q{x},{y+h} {x},{y+h-12} Z" fill="{dark}"/>')
        t(x + w / 2, y + h - 6, count, 17, 'bold', '#FFFFFF')
    gx0, gx1 = x + max(48, w * 0.42), x + w * 0.9
    gy0, gy1 = y + 10, y + h - band - 10
    cols = [3, 4, 3]
    pts = []
    for ci, n in enumerate(cols):
        cx = gx0 + (gx1 - gx0) * ci / (len(cols) - 1)
        pts.append([(cx, gy0 + (gy1 - gy0) * (k + 0.5) / n) for k in range(n)])
    for a, b in zip(pts, pts[1:]):
        for p in a:
            for q in b:
                A(f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{mid}" stroke-width="1.1" opacity="0.6"/>')
    r = min(5.5, (gy1 - gy0) / 10)
    for col in pts:
        for p in col:
            A(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="{r:.1f}" fill="#FFFFFF" stroke="{dark}" stroke-width="1.8"/>')
    m(x + 24, y + (h - band) / 2 + 14, letter, '', 36 if len(letter) == 1 else 26, fill=dark)

def vec(cx, cy, n=5, c=20, fill='#FFF3E6', stroke='#3D4651'):
    """single latent vector drawn as a column of cells."""
    y0 = cy - n * c / 2
    A(f'<rect x="{cx-c/2+4}" y="{y0+5}" width="{c}" height="{n*c}" fill="#000" opacity="0.10"/>')
    for k in range(n):
        A(f'<rect x="{cx-c/2}" y="{y0+k*c}" width="{c}" height="{c}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')

def chip(cx, cy, base, sub, w=78, h=44):
    A(f'<rect x="{cx-w/2}" y="{cy-h/2}" width="{w}" height="{h}" rx="10" fill="#FFFFFF" stroke="#E08A1E" stroke-width="2.4"/>')
    m(cx, cy + 9, base, sub, 26 if len(sub) <= 3 else 22)

def cheetah(x, y, s):
    A(f'<rect x="{x+5}" y="{y+6}" width="{s}" height="{s}" rx="6" fill="#000" opacity="0.10"/>')
    A(f'<rect x="{x}" y="{y}" width="{s}" height="{s}" rx="6" fill="#FAFAF7" stroke="#9AA0A8" stroke-width="2.5"/>')
    P = lambda a, b: f'{x+a*s:.1f},{y+b*s:.1f}'
    A(f'<line x1="{x+0.06*s}" y1="{y+0.8*s}" x2="{x+0.94*s}" y2="{y+0.8*s}" stroke="#B8BEC6" stroke-width="3"/>')
    for k in range(5):
        A(f'<line x1="{x+(0.1+k*0.18)*s}" y1="{y+0.8*s}" x2="{x+(0.06+k*0.18)*s}" y2="{y+0.86*s}" stroke="#C9CED5" stroke-width="2"/>')
    for leg in [[(0.28, 0.46), (0.17, 0.6), (0.27, 0.73), (0.33, 0.79)], [(0.72, 0.43), (0.8, 0.57), (0.7, 0.7), (0.77, 0.79)]]:
        A(f'<polyline points="{" ".join(P(a, b) for a, b in leg)}" fill="none" stroke="#5C4630" stroke-width="{s*0.04:.1f}" stroke-linecap="round" stroke-linejoin="round"/>')
        for a, b in leg[:3]:
            A(f'<circle cx="{x+a*s:.1f}" cy="{y+b*s:.1f}" r="{s*0.025:.1f}" fill="#2F6DB5"/>')
    A(f'<line x1="{x+0.25*s}" y1="{y+0.46*s}" x2="{x+0.76*s}" y2="{y+0.42*s}" stroke="#A9773F" stroke-width="{s*0.07:.1f}" stroke-linecap="round"/>')
    A(f'<ellipse cx="{x+0.83*s}" cy="{y+0.36*s}" rx="{s*0.07:.1f}" ry="{s*0.045:.1f}" fill="#A9773F" transform="rotate(-20 {x+0.83*s} {y+0.36*s})"/>')
    for k in range(3):
        A(f'<line x1="{x+0.05*s}" y1="{y+(0.34+k*0.07)*s}" x2="{x+0.15*s}" y2="{y+(0.34+k*0.07)*s}" stroke="#C9CED5" stroke-width="2.5" stroke-linecap="round"/>')

# ---------- title ----------
t(60, 62, 'TD-MPC2: score imagined futures by predicted reward', 44, 'bold', anchor='start')
t(60, 102, '5.0M parameters in five small MLPs · no goal image: the task is defined by reward', 26, 'normal', GRAY, anchor='start')

# ---------- state -> encoder -> z_t ----------
cheetah(70, 175, 200)
m(42, 395, 's', 't', 38)
t(170, 160, 'robot state', 22, 'bold', GRAY)
arrow('M170,382 L170,414')
mlp_card(80, 420, 180, 104, 'enc', 'h', '138K params')
arrow('M170,530 L170,556')
vec(170, 620, n=6, c=20, fill='#EAF2FB')
m(170, 718, 'z', 't', 34)
t(170, 748, 'one latent vector', 18, 'normal', GRAY)
A('<circle cx="380" cy="620" r="7" fill="#4A4F57"/>')
arrow('M182,620 L462,620')
arrow('M380,620 L380,272 Q380,260 392,260 L452,260')

# ---------- policy proposal lane ----------
A('<rect x="420" y="150" width="930" height="200" rx="28" fill="#EEF8F6" stroke="#9ED9D0" stroke-width="2"/>')
t(444, 184, 'policy proposals · once per decision', 22, 'bold', '#155A53', anchor='start')
lane = [(460, 'pi', 'π', '534K'), (620, 'dyn', 'd', '794K'), (780, 'pi', 'π', ''), (940, 'dyn', 'd', ''), (1130, 'pi', 'π', '')]
for i, (x, fam, L, cnt) in enumerate(lane):
    mlp_card(x, 220, 110, 80, fam, L, cnt)
for (x0, *_), (x1, *_) in zip(lane, lane[1:]):
    if x1 - x0 > 170:
        arrow(f'M{x0+116},260 L{x0+146},260'); dots(x0 + 160, 260, r=4, gap=12); arrow(f'M{x1-36},260 L{x1-8},260')
    else:
        arrow(f'M{x0+116},260 L{x1-8},260')
t(885, 330, 'roll the policy forward to propose P plans', 19, 'normal', '#155A53')
arrow('M1246,260 L1392,260', '#238B7F', 3.5)

# ---------- candidate pool ----------
QX, QY, QW, QH = 1400, 150, 420, 200
A(f'<rect x="{QX+7}" y="{QY+9}" width="{QW}" height="{QH}" rx="22" fill="#000" opacity="0.10"/>')
A(f'<rect x="{QX}" y="{QY}" width="{QW}" height="{QH}" rx="22" fill="url(#gSamp)" stroke="#D2691E" stroke-width="3"/>')
t(QX + QW / 2, QY + 40, 'N candidate plans', 27, 'bold')
for k in range(4):
    yy = QY + 66 + k * 22
    col = '#238B7F' if k == 0 else '#E08A1E'
    for j in range(5):
        A(f'<rect x="{QX+34+j*36}" y="{yy}" width="30" height="16" rx="4" fill="{col}" opacity="{0.95 if k == 0 else 0.75}"/>')
pts = ' '.join(f'{QX+228+k*1.1:.1f},{QY+150-62*math.exp(-((k-60)/20)**2):.1f}' for k in range(0, 121))
A(f'<polyline points="{pts}" fill="none" stroke="#D2691E" stroke-width="3.5"/>')
A(f'<line x1="{QX+222}" y1="{QY+151}" x2="{QX+366}" y2="{QY+151}" stroke="#9A4A0F" stroke-width="2"/>')
t(QX + 120, QY + 176, 'P from policy', 18, 'bold', '#155A53')
m(QX + 318, QY + 180, 'N−P from Gaussian(μ, σ)', '', 17)

# ---------- imagined rollout panel ----------
A('<rect x="420" y="392" width="1250" height="560" rx="34" fill="url(#gPanel)" stroke="#B8D6EE" stroke-width="2"/>')
t(444, 936, 'imagined rollout of every candidate, all N in parallel (latent space)', 21, 'bold', '#3C6E9A', anchor='start', style='italic')
YC = 620
D = [470, 720, 1030]
Z = [(650, 't+1'), (900, 't+2'), (1210, 't+H')]
subs = ['t', 't+1', 't+H−1']
# candidate plan rail
A('<rect x="476" y="438" width="676" height="64" rx="16" fill="none" stroke="#E08A1E" stroke-width="2.5" stroke-dasharray="9 6"/>')
t(1160, 430, 'one candidate plan', 18, 'bold', '#B35B12', anchor='end')
arrow(f'M{QX+QW/2},{QY+QH+6} C{QX+QW/2},{440} {1240},{470} {1160},{470}', '#E08A1E', 3, 'aho')
for x, s in zip(D, subs):
    chip(x + 60, 470, 'a', s)
    arrow(f'M{x+60},{493} L{x+60},{YC-50}')
    mlp_card(x, YC - 42, 120, 84, 'dyn', 'd', '794K' if x == D[0] else '')
dots(965, 470, r=4, gap=12)
for (zx, s), x in zip(Z, D):
    arrow(f'M{x+126},{YC} L{zx-18},{YC}')
    vec(zx, YC)
    m(zx, YC - 64, 'z', s, 28, hat=True)
arrow(f'M{462},{YC} L{462},{YC}')
arrow(f'M{650+14},{YC} L{720-8},{YC}')
arrow(f'M{900+14},{YC} L{945},{YC}')
dots(970, YC, r=4, gap=12)
arrow(f'M{995},{YC} L{1030-8},{YC}')
# rewards
RY = 712
for x, s in zip(D, subs):
    arrow(f'M{x+60},{YC+48} L{x+60},{RY-6}', '#7B4BB0', 2.6)
    mlp_card(x + 5, RY, 110, 76, 'rew', 'R', '582K' if x == D[0] else '')
# terminal: pi and Q ensemble
mlp_card(1290, 520, 110, 76, 'pi', 'π', '')
for i in range(4, -1, -1):
    mlp_card(1290 + i * 8, 642 - i * 8, 120, 84, 'rew', 'Q' if i == 0 else '', '5 × 582K' if i == 0 else '', shadow=(i == 4))
arrow('M1224,606 C1250,590 1262,566 1282,560')
arrow('M1224,634 C1250,650 1262,676 1282,682')
arrow('M1345,600 L1345,628')
t(1460, 562, 'policy picks', 17, 'normal', '#155A53', anchor='start')
m(1460, 586, 'a', 't+H', 22, anchor='start')
t(1460, 690, 'value of', 17, 'normal', '#4A2577', anchor='start')
t(1460, 712, 'last state', 17, 'normal', '#4A2577', anchor='start')
# return bar
BY = 826
segs = [(D[0], D[0] + 120, 'r', 't'), (D[1], D[1] + 120, 'r', 't+1'), (D[2], D[2] + 120, 'r', 't+H−1'), (1290, 1430, 'Q', '')]
for (x0, x1, b, s) in segs:
    A(f'<rect x="{x0}" y="{BY}" width="{x1-x0}" height="48" rx="10" fill="#E3D3F4" stroke="#7B4BB0" stroke-width="2.4"/>')
    m((x0 + x1) / 2, BY + 34, b, s, 26 if s != 't+H−1' else 22)
for xa, xb in ((D[0] + 120, D[1]), (D[2] + 120, 1290)):
    t((xa + xb) / 2, BY + 36, '+', 34, 'bold', '#4A2577')
t((D[1] + 120 + D[2]) / 2 - 18, BY + 36, '+', 34, 'bold', '#4A2577'); dots((D[1] + 120 + D[2]) / 2 + 12, BY + 24, r=4, gap=11, color='#4A2577')
for x in D:
    arrow(f'M{x+60},{RY+80} L{x+60},{BY-4}', '#7B4BB0', 2.4)
arrow(f'M{1360},{726} L{1360},{BY-4}', '#7B4BB0', 2.4)
t(1452, BY + 36, '=', 34, 'bold', '#4A2577')
A(f'<ellipse cx="1546" cy="{BY+24}" rx="70" ry="44" fill="url(#gCost)" stroke="#7B4BB0" stroke-width="3"/>')
m(1546, BY + 36, 'J', '', 36)
t(1546, BY - 30, 'plan score', 18, 'bold', '#5A2F8A')

# ---------- MPPI funnel ----------
FX, FY = 1930, 470
fun = f'{FX-170},{FY} {FX+170},{FY} {FX+40},{FY+230} {FX+40},{FY+290} {FX-40},{FY+290} {FX-40},{FY+230}'
fun_s = ' '.join(f'{float(p.split(",")[0])+7},{float(p.split(",")[1])+9}' for p in fun.split())
A(f'<polygon points="{fun_s}" fill="#000" opacity="0.10"/>')
A(f'<polygon points="{fun}" fill="url(#gHex)" stroke="#2F8A3E" stroke-width="3" stroke-linejoin="round"/>')
for k, (L, top) in enumerate([(230, True), (200, True), (150, False), (110, False), (70, False)]):
    yy = FY + 26 + k * 30
    A(f'<rect x="{FX-L/2}" y="{yy}" width="{L}" height="20" rx="5" fill="{"#2F8A3E" if top else "#B9C2BA"}"/>')
t(FX, FY + 194, 'keep top-K', 20, 'bold', '#1F6A2C')
t(FX, FY + 262, 'μ, σ', 22, 'bold', '#1F6A2C')
t(FX, FY - 20, 'MPPI update', 28, 'bold', '#1F6A2C')
t(FX, FY + 322, 'rank plans by J, then', 18, 'normal', GRAY)
t(FX, FY + 344, 'reweight the best ones', 18, 'normal', GRAY)
arrow(f'M1618,{BY+20} C1700,{BY+10} {FX-150},{760} {FX-110},{FY+190}', '#2F8A3E', 3.5, 'ahg')
# loop back to pool
A(f'<path d="M{FX+120},{FY-2} L{FX+120},{142} Q{FX+120},{120} {FX+98},{120} L{QX+QW-38},{120} Q{QX+QW-60},{120} {QX+QW-60},{136} L{QX+QW-60},{QY-9}" fill="none" stroke="#2F8A3E" stroke-width="4" stroke-linejoin="round" marker-end="url(#ahg)"/>')
LXc = 1990
A(f'<rect x="{LXc-140}" y="96" width="280" height="48" rx="24" fill="#2F8A3E"/>')
t(LXc - 112, 130, '×', 28, 'bold', '#FFFFFF', anchor='start')
m(LXc - 80, 131, 'I', '', 32, fill='#FFFFFF', anchor='start')
t(LXc - 58, 130, 'iterations', 28, 'bold', '#FFFFFF', anchor='start')
# execute
arrow(f'M{FX+44},{FY+260} L{FX+150},{FY+260}')
A(f'<rect x="{FX+156}" y="{FY+215}" width="200" height="90" rx="45" fill="#F1F2F4" stroke="#7A7A7A" stroke-width="2.5"/>')
t(FX + 256, FY + 252, 'execute', 22, 'bold', INK)
m(FX + 256, FY + 284, 'first action', '', 20, fill=GRAY)

# ---------- no-weights tags ----------
pill(QX + 90, QY + QH, 'no weights', False)
pill(FX + 120, FY + 60, 'no weights', False) if False else None
pill(FX + 225, FY + 120, 'no weights', False)
pill(1546, BY + 82, 'sum · no weights', False)

# ---------- legend ----------
A('<line x1="60" y1="985" x2="2360" y2="985" stroke="#E1E4E8" stroke-width="2"/>')
items = [('N', 'candidate plans'), ('P', 'plans proposed by the policy'), ('H', 'planning horizon'), ('K', 'elites kept'), ('I', 'iterations')]
lx = 60
for v, d in items:
    m(lx, 1028, v, '', 30, anchor='start'); t(lx + 34, 1027, '= ' + d, 23, 'normal', GRAY, anchor='start')
    lx += 34 + 23 * 0.52 * (len(d) + 2) + 60
t(60, 1072, "Parameter counts from TD-MPC2's 5M configuration (17-D state, 6-D action). Same letter = same network, reused at every step. All 5 Q networks are evaluated; the training-only target-Q copy is not counted.", 19, 'normal', GRAY, anchor='start')
A('</svg>')
open(OUT, 'w').write('\n'.join(o))
