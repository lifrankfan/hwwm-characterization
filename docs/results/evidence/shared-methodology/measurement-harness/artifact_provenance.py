"""Hash both world-model checkpoints, frozen encoder weights, and the fixed input files."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/research-summary/artifacts.json'))
    parser.add_argument('--capture-reset', action='store_true', help='Reconstruct the CPU reset input using the TD-MPC2 environment')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    reset_path = args.output.parent / 'tdmpc2-reset-fixture.json'
    if args.capture_reset:
        os.environ.setdefault('MUJOCO_GL', 'egl')
        sys.path.insert(0, str(root / 'tdmpc2/tdmpc2'))
        from omegaconf import OmegaConf
        from envs import make_env
        cfg = OmegaConf.load(root / 'tdmpc2/tdmpc2/config.yaml')
        cfg.task, cfg.obs, cfg.multitask = 'cheetah-run', 'state', False
        observation = make_env(cfg).reset()
        fixture = dict(task=cfg.task, seed=cfg.seed, shape=list(observation.shape),
            dtype=str(observation.dtype), values=observation.tolist(),
            sha256=hashlib.sha256(observation.numpy().tobytes()).hexdigest(),
            note='CPU-only reconstruction from the same environment reset protocol; supplements recorded task/seed and package versions')
        reset_path.parent.mkdir(parents=True, exist_ok=True)
        reset_path.write_text(json.dumps(fixture, indent=2) + '\n')
    paths = {
        'dino_world_model': 'checkpoints/outputs/pusht/checkpoints/model_latest.pth',
        'dino_frozen_encoder': '.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth',
        'dino_configuration': 'checkpoints/outputs/pusht/hydra.yaml',
        'tdmpc2_world_model': 'checkpoints/tdmpc2/cheetah-run-1.pt',
        'dino_episode_video': 'data/pusht_noise/val/obses/episode_000.mp4',
        'dino_states': 'data/pusht_noise/val/states.pth',
        'dino_relative_actions': 'data/pusht_noise/val/rel_actions.pth',
        'dino_velocities': 'data/pusht_noise/val/velocities.pth',
        'dino_sequence_lengths': 'data/pusht_noise/val/seq_lengths.pkl',
    }
    optional = root / 'data/pusht_noise/val/shapes.pkl'
    if optional.exists():
        paths['dino_shapes'] = str(optional.relative_to(root))
    if reset_path.exists():
        absolute = reset_path.resolve()
        paths['tdmpc2_reset_fixture'] = str(absolute.relative_to(root)) if absolute.is_relative_to(root) else str(absolute)
    artifacts = {}
    for name, relative in paths.items():
        path = root / relative
        info = path.stat()
        artifacts[name] = dict(path=relative, sha256=digest(path), bytes=info.st_size,
            modified_at=datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat())
    expected = {name: artifacts[name + '_world_model']['sha256'] for name in ['dino', 'tdmpc2']}
    matched = dict(dino=0, tdmpc2=0)
    for path in (root / 'results').rglob('*.json'):
        if not re.fullmatch(r'(first_step|warm_start)-[0-9]+\.json', path.name) and path.name != 'fixture.json':
            continue
        report = json.loads(path.read_text())
        if 'checkpoint_sha256' not in report:
            continue
        if report['checkpoint_sha256'] != expected[report['model']]:
            raise ValueError(f'Checkpoint does not match retained artifact: {path}')
        matched[report['model']] += 1
    result = dict(recorded_at=datetime.now(timezone.utc).isoformat(), artifacts=artifacts,
        checkpoint_reports_matched=matched,
        note='Artifact hashes collected from retained files; world-model hashes checked against available per-process reports. Encoder source revision is pinned in setup/dino-pusht.patch. This manifest supplements the per-process source and checkpoint metadata.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(artifacts=len(artifacts), checkpoint_reports_matched=matched)))


if __name__ == '__main__':
    main()
