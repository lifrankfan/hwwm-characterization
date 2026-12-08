#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export DATASET_DIR=${DATASET_DIR:-$ROOT/data}
export TORCH_HOME=${TORCH_HOME:-$ROOT/data/torch}
export OMP_NUM_THREADS=2
export MUJOCO_GL=egl
for env in dino tdmpc2; do
  "$ROOT/.venv/$env/bin/python" "$ROOT/scripts/check-deps.py"
done
"$ROOT/scripts/run-pusht.sh" --cfg job > /dev/null
"$ROOT/scripts/run-cheetah.sh" --cfg job > /dev/null
cd "$ROOT/dino_wm"
"$ROOT/.venv/dino/bin/python" - <<'PY'
import os
import torch
from datasets.pusht_dset import load_pusht_slice_train_val
from datasets.img_transforms import default_transform
splits, _ = load_pusht_slice_train_val(
    transform=default_transform(224), n_rollout=1,
    data_path=os.environ['DATASET_DIR'] + '/pusht_noise',
    num_hist=3, num_pred=1, frameskip=5)
for name, dataset in splits.items():
    obs, action, state = dataset[0][:3]
    assert obs['visual'].shape[-3:] == (3, 224, 224)
    assert torch.isfinite(obs['visual']).all()
    assert torch.isfinite(action).all()
    print(name, 'PushT slices:', len(dataset), 'image:', tuple(obs['visual'].shape),
          'action:', tuple(action.shape))
PY
cd "$ROOT/tdmpc2/tdmpc2"
"$ROOT/.venv/tdmpc2/bin/python" - <<'PY'
from types import SimpleNamespace
import torch
from envs import make_env
cfg = SimpleNamespace(task='cheetah-run', obs='state', seed=1, multitask=False,
                      get=lambda key, default=None: {'obs': 'state'}.get(key, default))
env = make_env(cfg)
obs = env.reset()
for _ in range(10):
    obs, reward, done, info = env.step(env.rand_act())
    assert torch.isfinite(obs).all() and torch.isfinite(reward)
print('Cheetah state:', tuple(obs.shape), 'action:', cfg.action_dim,
      'episode length:', cfg.episode_length)
PY
