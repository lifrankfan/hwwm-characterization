"""DINO-WM planning diagram (model only, symbolic)."""
import sys, os, html, math
OUT = sys.argv[1]
W, H = 2600, 1075
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_common import *
header(W, H)
# ---------- title ----------
t(60, 62, 'DINO-WM: planning by imagining futures in latent space', 44, 'bold', anchor='start')
t(60, 102, '42.2M parameters for planning: 22.1M frozen encoder + 20.1M predictor', 26, 'normal', GRAY, anchor='start')

# ---------- latent panel ----------
PX, PY, PW, PH = 50, 590, 2500, 310
A(f'<rect x="{PX}" y="{PY}" width="{PW}" height="{PH}" rx="34" fill="url(#gPanel)" stroke="#B8D6EE" stroke-width="2"/>')
t(80, PY + 40, 'latent space', 24, 'bold', '#3C6E9A', anchor='start', style='italic')

# ---------- history frames + encoder ----------
S = 200
for i, (ang, bx, by, dx) in enumerate([(40, 0.62, 0.6, 0.25), (32, 0.6, 0.57, 0.28), (25, 0.58, 0.55, 0.3)]):
    off = (2 - i) * 26
    pusht(110 + off, 180 - off + 52, S, ang=ang, bx=bx, by=by, dot=(dx, 0.74 - 0.03 * i))
m(58, 420, 'o', 't', 38)
m(372, 222, 'o', 't−M+1', 34, anchor='start')

t(210, 160, 'M past frames', 22, 'bold', GRAY)
arrow('M210,438 L210,462')
trapezoid(210, 466, 250, 140, 96, 'DINOv2')
arrow('M210,566 L210,655')

# z_t stack: M slabs of P patch tokens (D-dim each)
for i in range(2, -1, -1):
    tokens(112 + i * 16, 708 - i * 16, n=8, c=24)
m(212, 790, 'z', 't', 36)
t(212, 828, 'P patch tokens × M frames', 19, 'normal', GRAY)

# ---------- rollout chain ----------
YC = 720
P1, P2, P3 = 430, 830, 1250
LAT = [(560, 'z', 't+1'), (960, 'z', 't+2')]
arrow(f'M{112+8*24+40},{YC} L{P1-8},{YC}')
for px in (P1, P2, P3):
    prism(px, YC - 60, 74, 120)
for (lx, b, s), nxt in zip(LAT, (P2, None)):
    arrow(f'M{lx-46},{YC} L{lx-8},{YC}')
    tokens(lx, YC - 12, n=6, c=24, fill='#FFF3E6', top='#FBE2C6')
    m(lx + 72, YC + 64, b, s, 34, hat=True)
arrow(f'M{560+6*24+14},{YC} L{P2-8},{YC}')
arrow(f'M{960+6*24+14},{YC} L{1150},{YC}')
dots(1182, YC)
arrow(f'M{1212},{YC} L{P3-8},{YC}')
t(P1 + 50, YC + 104, 'ViT predictor', 21, 'bold', '#9A4A0F')

# ---------- actions + sampler ----------
AY = 500
acts = [(P1 + 37, 'a', 't'), (P2 + 37, 'a', 't+1'), (P3 + 37, 'a', 't+H−1')]
for ax, b, s in acts:
    action(ax, AY, b, s)
    arrow(f'M{ax},{AY+48} L{ax},{YC-92}')
dots((P2 + P3) / 2 + 37, AY)
# sampler card with bell curve
SX, SY, SW, SH = 600, 190, 520, 190
shadow_rect(SX, SY, SW, SH, 22)
A(f'<rect x="{SX}" y="{SY}" width="{SW}" height="{SH}" rx="22" fill="url(#gSamp)" stroke="#D2691E" stroke-width="3"/>')
pts = ' '.join(f'{SX+40+k*1.6:.1f},{SY+150-95*math.exp(-((k-60)/22)**2):.1f}' for k in range(0, 121))
A(f'<polyline points="{pts}" fill="none" stroke="#D2691E" stroke-width="4"/>')
A(f'<line x1="{SX+30}" y1="{SY+152}" x2="{SX+240}" y2="{SY+152}" stroke="#9A4A0F" stroke-width="2"/>')
for k in (30, 48, 60, 70, 86):
    xx = SX + 40 + k * 1.6
    A(f'<circle cx="{xx}" cy="{SY+152}" r="6" fill="#E08A1E" stroke="#FFFFFF" stroke-width="1.5"/>')
t(SX + 370, SY + 70, 'Sample N', 30, 'bold', anchor='middle')
t(SX + 370, SY + 106, 'action sequences', 24, 'normal', INK)
m(SX + 370, SY + 152, 'a ~ Gaussian(μ, σ)', '', 28)
for ax, _, _ in acts:
    arrow(f'M{SX+SW/2 + (ax-(P2+37))*0.25},{SY+SH} C{SX+SW/2 + (ax-(P2+37))*0.35},{SY+SH+40} {ax},{AY-110} {ax},{AY-58}', '#E08A1E', 3, 'aho')

# ---------- goal + cost ----------
GX = 1516  # goal column center
pusht(GX - 100, 196, S, ang=-10, bx=0.5, by=0.46, dot=(0.72, 0.3), goal=True, gang=-10)
m(GX + 130, 230, 'o', 'g', 36, anchor='start')
t(GX, 178, 'goal image', 22, 'bold', GRAY)
arrow(f'M{GX},{404} L{GX},{426}')
trapezoid(GX, 430, 230, 130, 84, 'DINOv2')
arrow(f'M{GX},{514} L{GX},{642}')
# cost box
CX0, CY0, CW, CHh = 1400, 618, 560, 262
A(f'<rect x="{CX0}" y="{CY0}" width="{CW}" height="{CHh}" rx="22" fill="none" stroke="#7B4BB0" stroke-width="3" stroke-dasharray="12 8"/>')
tokens(1420, 660, n=8, c=24, fill='#EAF2FB', top='#D6E5F5')
m(1648, 682, 'z', 'g', 32, anchor='start')
arrow(f'M{P3+74+40},{YC} L{1412},{YC}')
tokens(1420, YC - 12, n=8, c=24, fill='#FFF3E6', top='#FBE2C6')
m(1516, YC + 64, 'z', 't+H', 32, hat=True)
# cost ellipse
ECX, ECY = 1820, 760
A(f'<ellipse cx="{ECX+6}" cy="{ECY+8}" rx="118" ry="78" fill="#000" opacity="0.10"/>')
A(f'<ellipse cx="{ECX}" cy="{ECY}" rx="118" ry="78" fill="url(#gCost)" stroke="#7B4BB0" stroke-width="3"/>')
t(ECX, ECY - 22, 'Planning cost', 22, 'bold', '#5A2F8A')
xx = ECX - 92
xx = m(xx, ECY + 22, '‖', '', 28, anchor='start')
xx = m(xx, ECY + 22, 'z', 't+H', 28, hat=True, anchor='start')
xx = m(xx + 8, ECY + 22, '−', '', 28, anchor='start') + 8
xx = m(xx, ECY + 22, 'z', 'g', 28, anchor='start')
m(xx, ECY + 22, '‖²', '', 28, anchor='start')
t(ECX, ECY + 54, 'per candidate', 17, 'normal', GRAY)
arrow(f'M{1640},{672} C{1690},{672} {1720},{690} {1745},{705}', '#7B4BB0', 3)
arrow(f'M{1640},{YC} C{1670},{YC} {1690},{740} {1700},{748}', '#7B4BB0', 3)

# ---------- CEM refit hexagon ----------
HXc, HYc, R = 2140, 390, 135
hp = ' '.join(f'{HXc+R*math.cos(math.radians(a)):.1f},{HYc+R*0.78*math.sin(math.radians(a)):.1f}' for a in range(0, 360, 60))
hs = ' '.join(f'{HXc+7+R*math.cos(math.radians(a)):.1f},{HYc+9+R*0.78*math.sin(math.radians(a)):.1f}' for a in range(0, 360, 60))
A(f'<polygon points="{hs}" fill="#000" opacity="0.10"/>')
A(f'<polygon points="{hp}" fill="url(#gHex)" stroke="#2F8A3E" stroke-width="3" stroke-linejoin="round"/>')
t(HXc, HYc - 22, 'CEM refit', 30, 'bold', '#1F6A2C')
t(HXc, HYc + 14, 'keep top-K', 22, 'normal', INK)
m(HXc, HYc + 48, 'update μ, σ', '', 24)
arrow(f'M{ECX+70},{ECY-64} C{ECX+95},{575} {HXc},{590} {HXc},{HYc+R*0.78*0.866+10}', '#2F8A3E', 3.5, 'ahg')
# loop back to sampler
_sx = SX + SW / 2; _ht = HYc - R * 0.78 * 0.866
A(f'<path d="M{HXc},{_ht-2} L{HXc},{150} Q{HXc},{128} {HXc-22},{128} L{_sx+22},{128} Q{_sx},{128} {_sx},{150} L{_sx},{SY-9}" fill="none" stroke="#2F8A3E" stroke-width="4" stroke-linejoin="round" marker-end="url(#ahg)"/>')
LXc = 1370
A(f'<rect x="{LXc-140}" y="{104}" width="280" height="48" rx="24" fill="#2F8A3E"/>')
t(LXc - 112, 138, '×', 28, 'bold', '#FFFFFF', anchor='start')
m(LXc - 80, 139, 'I', '', 32, fill='#FFFFFF', anchor='start')
t(LXc - 58, 138, 'iterations', 28, 'bold', '#FFFFFF', anchor='start')
# output
arrow(f'M{HXc+R+4},{HYc} L{2330},{HYc}')
A(f'<rect x="{2336}" y="{HYc-50}" width="200" height="100" rx="50" fill="#F1F2F4" stroke="#7A7A7A" stroke-width="2.5"/>')
t(2436, HYc - 8, 'execute', 22, 'bold', INK)
m(2436, HYc + 28, 'first action', '', 20, fill=GRAY)

# ---------- parameter tags ----------
pill(210, 566, '22.1M params · frozen')
pill(GX, 516, 'same encoder · frozen')
pill(P1 + 50, YC + 142, '20.1M params · shared by every step')
pill(SX + SW - 90, SY, 'no weights', False)
pill(ECX, ECY + 84, 'no weights', False)
pill(HXc + R - 20, HYc - 92, 'no weights', False)

# ---------- legend ----------
A('<line x1="60" y1="940" x2="2540" y2="940" stroke="#E1E4E8" stroke-width="2"/>')
items = [('M', 'past frames'), ('P', 'patch tokens per frame'), ('N', 'candidate action sequences'),
         ('H', 'planning horizon'), ('K', 'elites kept'), ('I', 'CEM iterations')]
lx = 60
for v, d in items:
    m(lx, 985, v, '', 30, anchor='start'); t(lx + 34, 984, '= ' + d, 23, 'normal', GRAY, anchor='start')
    lx += 34 + 23 * 0.52 * (len(d) + 2) + 60
t(60, 1040, 'Predictor count includes the 160-parameter action and proprioception embeddings. The full model is 52.3M; the other 10.1M is an image decoder used only for visualization, not in the planning path.', 19, 'normal', GRAY, anchor='start')
A('</svg>')
open(OUT, 'w').write('\n'.join(o))
