#!/usr/bin/env python3
"""Render recorded DINO-WM controls on CPU; no model inference or GPU jobs."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

# Also enforce the CPU-only path when invoked without the shell wrapper.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['MUJOCO_GL'] = 'egl'
os.environ['PYOPENGL_PLATFORM'] = 'egl'
os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'
os.environ['EGL_PLATFORM'] = 'surfaceless'
os.environ['__EGL_VENDOR_LIBRARY_FILENAMES'] = os.environ.get(
    'REACH_MESA_VENDOR_JSON', '/usr/share/glvnd/egl_vendor.d/50_mesa.json')

import imageio.v2 as imageio
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont

from reach_env import make_env, matched_goal, observation

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=16)
def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    for path in (Path('/usr/share/fonts/truetype/dejavu') / name,
                 Path('/usr/share/fonts/dejavu-sans-fonts') / name, Path(name)):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    raise RuntimeError('DejaVu Sans font unavailable; install a CPU font or update the font path')


def compose(start, current, goal, step, total, distance, success, seed, fps, cycle):
    canvas = Image.new('RGB', (1360, 768), '#101c2c')
    draw = ImageDraw.Draw(canvas)
    draw.text((32, 24), 'ReachV3 / DINO-WM', font=font(34, True), fill='#f3f7fc')
    draw.text((32, 78), f'CPU replay of recorded DINO-WM controls  |  seed {seed}',
              font=font(20), fill='#bacbde')
    badge = 'SUCCESS' if success else 'REPLAY IN PROGRESS'
    color = '#47d7a1' if success else '#8cc9ee'
    draw.text((1000, 38), badge, font=font(24, True), fill=color)
    panels = [(start, 'Start (same seeded task)'),
              (current, 'Recorded DINO-WM motion'),
              (goal, 'Goal reference (expert observation)')]
    for x, (frame, label) in zip((32, 472, 912), panels):
        draw.text((x, 126), label, font=font(20, True), fill='#f3f7fc')
        # Meta-World's observation is vertically inverted for this pinned stack.
        # Correct presentation here; preserve the original model/dataset inputs.
        image = Image.fromarray(frame).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        image = image.resize((416, 416), Image.Resampling.BICUBIC)
        canvas.paste(image, (x, 164))
        draw.rectangle((x, 164, x + 415, 579), outline='#4d637c', width=1)
    draw.text((32, 602), 'Motion uses saved CEM/MPC actions; the expert supplies only the reference goal observation.',
              font=font(19), fill='#bacbde')
    measurement = (f'Benchmark distance: {distance * 100:.2f} cm   |   success threshold: 5.00 cm'
                   if distance is not None else 'Benchmark distance is measured after the first recorded action.')
    draw.text((32, 641), measurement, font=font(25, True), fill=color)
    draw.text((1100, 646), f'Action {step:02d}/{total}', font=font(20), fill='#f3f7fc')
    draw.rounded_rectangle((32, 688, 1328, 700), radius=5, fill='#34465b')
    if step:
        draw.rounded_rectangle((32, 688, 32 + int(1296 * step / total), 700), radius=5, fill=color)
    draw.text((32, 724), f'Accelerated playback: {fps} actions/s  |  recorded mean control cycle: {cycle:.3f} s/action',
              font=font(19), fill='#bacbde')
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'outputs/reach-v3-continuation-v1/closed-loop-eval-recovered.json')
    parser.add_argument('--seed', type=int, default=10001)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/reach-v3-continuation-v1/demo')
    parser.add_argument('--fps', type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.fps <= 30:
        parser.error('fps must be between 1 and 30')
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Refusing to overwrite a nonempty demo: {out}')
    source = args.source.resolve()
    report = json.loads(source.read_text())
    matches = [e for e in report['episodes'] if e['seed'] == args.seed]
    if len(matches) != 1:
        raise ValueError('Need exactly one saved episode for the requested seed')
    episode = matches[0]
    actions = np.asarray(episode['action_trace'], dtype=np.float32)
    expected = np.asarray(episode['proprio_trace'], dtype=np.float64)
    if (actions.shape != (episode['steps'], 4) or expected.shape != (len(actions) + 1, 4)
            or not np.isfinite(actions).all() or (np.abs(actions) > 1).any()):
        raise ValueError('Invalid recorded controls/proprioception alignment')
    cfg = OmegaConf.load(Path(report['checkpoint']).parent.parent / 'hydra.yaml')
    metadata = json.loads((Path(cfg.env.dataset.data_path) / 'metadata.json').read_text())
    image_size, camera = metadata['image_size'], metadata['camera']
    settled = report.get('goal_fixture', {}).get('consecutive_expert_successes', 1)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    goal, goal_initial = matched_goal(args.seed, image_size, camera, settle_steps=settled)
    env = make_env(args.seed, image_size, camera, report['workload']['max_steps'])
    video = out / f'reach-v3-dino-wm-seed{args.seed}.mp4'
    traces, measurements = [], []
    success = False
    first_success = None
    frame_count = 0
    try:
        state, _ = env.reset(seed=args.seed)
        np.testing.assert_allclose(state, goal_initial, atol=1e-6, rtol=0)
        first = observation(env, state)
        from OpenGL import GL
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        if not any(name in renderer.lower() for name in ('llvmpipe', 'softpipe')):
            raise RuntimeError(f'Expected CPU software renderer, got {renderer}')
        traces.append(np.asarray(state[:4]).copy())
        initial = compose(first['visual'], first['visual'], goal['visual'], 0, len(actions), None,
                          False, args.seed, args.fps, episode['mean_control_cycle_seconds'])
        with imageio.get_writer(str(video), format='FFMPEG', mode='I', fps=args.fps,
                                codec='libx264', pixelformat='yuv420p', quality=8,
                                ffmpeg_params=['-threads', '2'], ffmpeg_log_level='error') as writer:
            for _ in range(args.fps):
                writer.append_data(np.asarray(initial))
                frame_count += 1
            for index, action in enumerate(actions, 1):
                state, _, terminated, truncated, info = env.step(action)
                traces.append(np.asarray(state[:4]).copy())
                success |= bool(info.get('success', False))
                if success and first_success is None:
                    first_success = index
                distance = float(info['obj_to_target'])
                measurements.append({'action': index, 'benchmark_distance_m': distance,
                                     'success': bool(info.get('success', False))})
                current = observation(env, state)
                final = compose(first['visual'], current['visual'], goal['visual'], index, len(actions),
                                distance, success, args.seed, args.fps, episode['mean_control_cycle_seconds'])
                writer.append_data(np.asarray(final))
                frame_count += 1
                if index % 20 == 0:
                    print(json.dumps({'rendered_actions': index, 'device': 'cpu'}), flush=True)
                if (terminated or truncated) and index != len(actions):
                    raise RuntimeError('Replay terminated before all recorded controls were applied')
            error = float(np.max(np.abs(np.asarray(traces) - expected)))
            if error > 1e-6 or success != bool(episode['success']):
                raise RuntimeError(f'Replay differs from the saved run: trace error={error}, success={success}')
            for _ in range(3 * args.fps):
                writer.append_data(np.asarray(final))
                frame_count += 1
        final.save(out / 'reach-v3-success.png')
        initial.save(out / 'reach-v3-start.png')
    finally:
        env.close()
    with imageio.get_reader(str(video), format='FFMPEG', input_params=['-threads', '2']) as reader:
        encoded_frames = reader.count_frames()
        encoded = reader.get_meta_data()
    if encoded_frames != frame_count or abs(encoded['fps'] - args.fps) > 1e-6:
        raise RuntimeError('Encoded video frame count or playback rate differs from the intended demo')
    proof = {'seed': args.seed, 'success': success, 'recorded_actions': len(actions),
             'first_success_action': first_success, 'final_benchmark_distance_m': measurements[-1]['benchmark_distance_m'],
             'success_threshold_m': 0.05, 'max_proprio_trace_absolute_error': error,
             'renderer': renderer, 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
             'neural_inference_performed': False, 'gpu_requests': 0,
             'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
             'checkpoint_from_recorded_run': report['checkpoint'],
             'goal_consecutive_expert_success_steps': settled,
             'recorded_mean_control_cycle_seconds': episode['mean_control_cycle_seconds'],
             'playback_actions_per_second': args.fps, 'video_frames': encoded_frames,
             'video_seconds': encoded_frames / args.fps, 'video_resolution': [1360, 768],
             'encoder': 'CPU libx264, yuv420p', 'video': str(video),
             'display_transform': 'vertical flip of simulator panels only',
             'render_and_encode_wall_seconds': time.perf_counter() - started,
             'notes': ['This is a CPU simulator replay of recorded DINO-WM/CEM controls, not fresh neural-policy evaluation.',
                       'The expert generates only the reference goal frame on a separate environment.',
                       'Playback is accelerated; original recorded controller latency is reported separately.',
                       'One successful development trajectory does not establish reliable success across tasks/seeds.'],
             'measurements': measurements}
    (out / 'replay-report.json').write_text(json.dumps(proof, indent=2) + '\n')
    (out / 'README.md').write_text(f'''# ReachV3 / DINO-WM recorded-control demo

Play `{video.name}`. The three panels show the original start, CPU-replayed
motion, and the expert-generated reference goal observation. The moving robot
executes the saved DINO-WM/CEM controls; no neural model is rerun.
Simulator panels are vertically flipped for upright display; the recorded
observations, model inputs, and controls are unchanged.

Seed **{args.seed}**, **{len(actions)} actions**, benchmark success **{success}**.
Final benchmark distance **{measurements[-1]['benchmark_distance_m'] * 100:.4f} cm**,
threshold **5 cm**. The replay matches the original proprioception trace within
**{error:.3g}**. Rendering uses **{renderer}**, with CUDA hidden and CPU libx264
encoding. No GPU job was submitted and no GPU time was used.

Playback is **{args.fps} recorded actions/s**, with a one-second initial hold and
three-second final hold: **{encoded_frames / args.fps:.1f} seconds total**.
The original controller averaged **{episode['mean_control_cycle_seconds']:.3f}
s/action**; video duration is not controller runtime.

`reach-v3-success.png` is the final poster. `replay-report.json` preserves source
capture_metadata, per-action benchmark distances, validation, and encoding metadata.
The original result was one success among two completed development trials; a
third trial timed out. This selected successful replay is a demonstration,
not an estimate of general success rate or an official MT1 result.

Recreate in a new directory using CPU only:

```bash
./scripts/render-reach-demo.sh --seed {args.seed} --output outputs/reach-v3-demo-copy
```
''')
    print(json.dumps({key: proof[key] for key in ('video', 'success', 'recorded_actions',
                     'final_benchmark_distance_m', 'renderer', 'video_seconds', 'render_and_encode_wall_seconds')}, indent=2))


if __name__ == '__main__':
    main()
