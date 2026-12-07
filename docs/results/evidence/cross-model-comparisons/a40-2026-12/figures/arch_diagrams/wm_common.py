"""DINO-WM planning diagram (model only, symbolic)."""
import sys, html, math
SANS = "Inter, Helvetica, Arial, sans-serif"
SERIF = "'Times New Roman', 'Liberation Serif', serif"
INK = '#1F2328'; GRAY = '#666B73'
BLUE = ('#DCE8F7', '#2F6DB5'); ORANGE = ('#FDE6CF', '#D2691E')
PURPLE = ('#ECE0F7', '#7B4BB0'); GREEN = ('#DDF1DE', '#2F8A3E')
o = []
A = o.append
def t(x, y, s, size=24, w='normal', fill=INK, anchor='middle', font=SANS, style='normal'):
    A(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{w}" font-style="{style}" fill="{fill}" text-anchor="{anchor}">{html.escape(s)}</text>')
def m(x, y, base, sub='', size=34, hat=False, fill=INK, anchor='middle', sup=''):
    """math label: italic serif base + subscript, laid out as separate texts."""
    def wid(st, sz):
        return sum((0.30 if ch in 'it1()|,. ' else 0.62 if ch in 'MNHKσμ‖' else 0.5) for ch in st) * sz
    ss = size * 0.64
    bw, sw = wid(base, size), wid(sub, ss)
    x0 = x - (bw + sw) / 2 if anchor == 'middle' else x
    A(f'<text x="{x0:.1f}" y="{y}" font-family="{SERIF}" font-size="{size}" font-style="italic" fill="{fill}">{html.escape(base)}</text>')
    if sub:
        A(f'<text x="{x0+bw+1:.1f}" y="{y+size*0.28:.1f}" font-family="{SERIF}" font-size="{ss:.1f}" font-style="italic" fill="{fill}">{html.escape(sub)}</text>')
    if hat:
        hx = x0 + bw * 0.55
        A(f'<path d="M{hx-size*0.17:.1f},{y-size*0.58:.1f} L{hx:.1f},{y-size*0.76:.1f} L{hx+size*0.17:.1f},{y-size*0.58:.1f}" fill="none" stroke="{fill}" stroke-width="2.2"/>')
    return x0 + bw + sw
def dots(cx, cy, r=5, gap=16, color=GRAY):
    for k in (-1, 0, 1):
        A(f'<circle cx="{cx+k*gap}" cy="{cy}" r="{r}" fill="{color}"/>')
def arrow(d, color='#4A4F57', sw=3.5, marker='ah'):
    A(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" marker-end="url(#{marker})"/>')
def shadow_rect(x, y, w, h, rx=14):
    A(f'<rect x="{x+7}" y="{y+9}" width="{w}" height="{h}" rx="{rx}" fill="#000" opacity="0.10"/>')

def header(W, H):
    A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    A('<defs>'
      '<marker id="ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#4A4F57"/></marker>'
      '<marker id="aho" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#E08A1E"/></marker>'
      '<marker id="ahg" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2F8A3E"/></marker>'
      '<linearGradient id="gEnc" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#5B8FD0"/><stop offset="1" stop-color="#2F5F9E"/></linearGradient>'
      '<linearGradient id="gPredF" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#F3A65A"/><stop offset="1" stop-color="#E0812C"/></linearGradient>'
      '<linearGradient id="gPanel" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#E6F2FC"/><stop offset="1" stop-color="#D5E9F8"/></linearGradient>'
      '<linearGradient id="gCost" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#F1E7FA"/><stop offset="1" stop-color="#DCC8F0"/></linearGradient>'
      '<linearGradient id="gHex" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#E7F6E8"/><stop offset="1" stop-color="#C7E8CA"/></linearGradient>'
      '<linearGradient id="gSamp" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFF4E6"/><stop offset="1" stop-color="#FDE3C4"/></linearGradient>'
      '<linearGradient id="gRew" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#9C74CF"/><stop offset="1" stop-color="#7B4BB0"/></linearGradient>'
      '<linearGradient id="gPi" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#3FB3A5"/><stop offset="1" stop-color="#238B7F"/></linearGradient>'
      '</defs>')
    A(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')
    
# ---------- primitives ----------
def pusht(x, y, s, ang=25, bx=0.58, by=0.55, dot=(0.3, 0.72), goal=True, gang=-10):
    """Push-T frame: card with target T (green), block T (gray), agent dot (blue)."""
    A(f'<rect x="{x+5}" y="{y+6}" width="{s}" height="{s}" rx="6" fill="#000" opacity="0.10"/>')
    A(f'<rect x="{x}" y="{y}" width="{s}" height="{s}" rx="6" fill="#FAFAF7" stroke="#9AA0A8" stroke-width="2.5"/>')
    def T(cx, cy, a, fill, op, stroke='none'):
        u = s * 0.11
        A(f'<g transform="translate({cx},{cy}) rotate({a})" opacity="{op}">'
          f'<rect x="{-2*u}" y="{-1.6*u}" width="{4*u}" height="{u}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
          f'<rect x="{-0.5*u}" y="{-0.6*u}" width="{u}" height="{2.9*u}" fill="{fill}" stroke="{stroke}" stroke-width="2"/></g>')
    if goal: T(x + s * 0.5, y + s * 0.46, gang, '#4CB46A', 0.55)
    T(x + s * bx, y + s * by, ang, '#6E7681', 1)
    A(f'<circle cx="{x+s*dot[0]}" cy="{y+s*dot[1]}" r="{s*0.055}" fill="#2F6DB5"/>')

def trapezoid(cx, ytop, wtop, wbot, h, label, sub=None):
    p = f'{cx-wtop/2},{ytop} {cx+wtop/2},{ytop} {cx+wbot/2},{ytop+h} {cx-wbot/2},{ytop+h}'
    A(f'<polygon points="{" ".join(f"{float(a.split(",")[0])+6},{float(a.split(",")[1])+8}" for a in p.split())}" fill="#000" opacity="0.12"/>')
    A(f'<polygon points="{p}" fill="url(#gEnc)" stroke="#23497A" stroke-width="2.5" stroke-linejoin="round"/>')
    t(cx, ytop + h * 0.52 + (0 if sub else 8), label, 28, 'bold', '#FFFFFF')
    if sub: t(cx, ytop + h * 0.52 + 30, sub, 19, 'normal', '#DDE8F7')

def tokens(x, y, n=8, c=24, fill='#FFFFFF', stroke='#3D4651', depth=7, top='#E9EDF2'):
    """row of patch-token cells with a 3D top face."""
    for i in range(n):
        cx = x + i * c
        A(f'<polygon points="{cx},{y} {cx+depth},{y-depth} {cx+c+depth},{y-depth} {cx+c},{y}" fill="{top}" stroke="{stroke}" stroke-width="1.5"/>')
    A(f'<polygon points="{x+n*c},{y} {x+n*c+depth},{y-depth} {x+n*c+depth},{y+c-depth} {x+n*c},{y+c}" fill="#C9D0D8" stroke="{stroke}" stroke-width="1.5"/>')
    for i in range(n):
        A(f'<rect x="{x+i*c}" y="{y}" width="{c}" height="{c}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')

PRISM = {'orange': ('url(#gPredF)', '#F8C38E', '#B9601C', '#9A4A0F'),
         'purple': ('url(#gRew)', '#CDB4EA', '#5E3592', '#4A2577'),
         'teal': ('url(#gPi)', '#9ED9D0', '#1B6F66', '#155A53')}
def prism(x, y, w, h, d=26, color='orange', base='p', sub='θ', size=40, shadow=True):
    """3D block for a learned network."""
    front, top, side, edge = PRISM[color]
    if shadow:
        A(f'<rect x="{x+8}" y="{y+10}" width="{w+d}" height="{h}" rx="4" fill="#000" opacity="0.10"/>')
    A(f'<polygon points="{x},{y} {x+d},{y-d} {x+w+d},{y-d} {x+w},{y}" fill="{top}" stroke="{edge}" stroke-width="2.2" stroke-linejoin="round"/>')
    A(f'<polygon points="{x+w},{y} {x+w+d},{y-d} {x+w+d},{y+h-d} {x+w},{y+h}" fill="{side}" stroke="{edge}" stroke-width="2.2" stroke-linejoin="round"/>')
    A(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{front}" stroke="{edge}" stroke-width="2.2"/>')
    if base:
        m(x + w / 2, y + h / 2 + size * 0.3, base, sub, size, fill='#FFFFFF')

def pill(cx, cy, text, weights=True, size=19):
    """parameter-count tag: dark for learned weights, dashed gray for no weights."""
    w = 0.56 * size * len(text) + 26
    if weights:
        A(f'<rect x="{cx-w/2:.1f}" y="{cy-size*0.9:.1f}" width="{w:.1f}" height="{size*1.8:.1f}" rx="{size*0.9:.1f}" fill="#2B3138" stroke="#FFFFFF" stroke-width="2"/>')
        t(cx, cy + size * 0.36, text, size, 'bold', '#FFFFFF')
    else:
        A(f'<rect x="{cx-w/2:.1f}" y="{cy-size*0.9:.1f}" width="{w:.1f}" height="{size*1.8:.1f}" rx="{size*0.9:.1f}" fill="#FFFFFF" stroke="#8A9099" stroke-width="2" stroke-dasharray="5 4"/>')
        t(cx, cy + size * 0.36, text, size, 'bold', '#6A7079', style='italic')

def action(cx, cy, base, sub, r=40):
    for i in (2, 1):
        A(f'<circle cx="{cx+i*7}" cy="{cy-i*7}" r="{r}" fill="#FFF7EC" stroke="#E08A1E" stroke-width="1.6" opacity="0.8"/>')
    A(f'<circle cx="{cx}" cy="{cy}" r="{r+7}" fill="none" stroke="#E08A1E" stroke-width="3" stroke-dasharray="7 5"/>')
    A(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#FFFFFF" stroke="#4A4F57" stroke-width="2.4"/>')
    m(cx - (8 if len(sub) > 2 else 4), cy + 10, base, sub, 32 if len(sub) <= 3 else 28)

