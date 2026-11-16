"""CPU-only protocol and accounting helpers. No model imports."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NATIVE = dict(samples=300, elites=30, iterations=10, horizon=5)
MATCHED = dict(samples=64, elites=8, iterations=3, horizon=3)
CONFIGS = {'native': NATIVE, 'comparison': MATCHED,
           'candidates16': dict(MATCHED, samples=16),
           'candidates256': dict(MATCHED, samples=256),
           'iterations1': dict(MATCHED, iterations=1),
           'iterations6': dict(MATCHED, iterations=6)}
# Sequential caps, including model loading and saving; never a Cartesian grid.
PHASES = [(f'native-{b}', 'native', 1500, b) for b in range(3)] + [
    (f'comparison-{b}', 'comparison', 900, b) for b in range(3)] + [
    ('diagnostics', 'diagnostics', 900, 0), ('timeline', 'timeline', 600, 0),
    ('calibrate', 'calibrate', 300, 0), ('counter-probe', 'counter-probe', 180, 0),
    ('counter-history', 'counter-history', 450, 0),
    ('counter-predict', 'counter-predict', 450, 0), ('quality', 'quality', 3000, 0)]
PLANNED_SECONDS = sum(p[2] for p in PHASES)  # 13080; 1320 seconds outer margin.

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def dump(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, default=str) + '\n', encoding='utf-8')
    temp.replace(path)

def append(path, data):
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(data, default=str) + '\n')
        f.flush()

def quantile(values, q):
    """Nearest-rank empirical quantile, including for small samples."""
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)] if values else None

def converged(values):
    if len(values) < 15:
        return False
    windows = [values[-15:-10], values[-10:-5], values[-5:]]
    medians = [quantile(w, .5) for w in windows]
    tails = [quantile(w, .95) for w in windows]
    return ((max(medians)-min(medians))/min(medians) <= .02 and
            (max(tails)-min(tails))/min(tails) <= .05)

def source_files():
    files = list((ROOT/'scripts').glob('*.py'))
    files += list((ROOT/'experiments/reach_comparison').glob('*'))
    files += list((ROOT/'dino_wm').rglob('*.py'))
    files += [ROOT/'characerization_plan.md']
    return sorted(p for p in files if p.is_file())
