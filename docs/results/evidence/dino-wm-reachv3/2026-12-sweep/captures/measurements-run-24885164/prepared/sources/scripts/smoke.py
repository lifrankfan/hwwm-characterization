#!/usr/bin/env python3
"""One real GPU optimizer update using upstream trainers/models and real task data."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) < 2 or sys.argv[1] not in ('pusht', 'cheetah'):
    raise SystemExit('Usage: smoke.py {pusht|cheetah} [Hydra overrides]')
task = sys.argv.pop(1)
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('WANDB_MODE', 'disabled')
os.environ.setdefault('DATASET_DIR', str(ROOT / 'data'))
os.environ.setdefault('TORCH_HOME', str(ROOT / 'data/torch'))
source = ROOT / ('dino_wm' if task == 'pusht' else 'tdmpc2/tdmpc2')
sys.path.insert(0, str(source))
os.chdir(source)
import hydra
import torch


@hydra.main(config_path=str(source / 'conf' if task == 'pusht' else source),
            config_name='train' if task == 'pusht' else 'config')
def main(cfg):
    if not torch.cuda.is_available():
        raise RuntimeError('GPU smoke test requires a Slurm NVIDIA GPU allocation')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    if task == 'pusht':
        from train import Trainer
        trainer = Trainer(cfg)
        obs, act, _ = next(iter(trainer.dataloaders['train']))
        trainer.model.train()
        _, _, _, loss, _ = trainer.model(obs, act)
        assert torch.isfinite(loss).all(), loss
        trainer.accelerator.backward(loss)
        trainer.predictor_optimizer.step()
        trainer.action_encoder_optimizer.step()
        trainer.decoder_optimizer.step()
        print('PushT GPU forward/backward/update passed; loss:', loss.item(), flush=True)
        trainer.wandb_run.finish()
    else:
        from common.parser import parse_cfg
        from common.seed import set_seed
        from common.buffer import Buffer
        from envs import make_env
        from tdmpc2 import TDMPC2
        from trainer.online_trainer import OnlineTrainer
        from types import SimpleNamespace
        cfg = parse_cfg(cfg)
        set_seed(cfg.seed)
        env = make_env(cfg)
        agent = TDMPC2(cfg)
        buffer = Buffer(cfg)
        holder = SimpleNamespace(env=env)
        obs = env.reset()
        transitions = [OnlineTrainer.to_td(holder, obs)]
        for _ in range(32):
            action = env.rand_act()
            obs, reward, done, info = env.step(action)
            transitions.append(OnlineTrainer.to_td(holder, obs, action, reward, info['terminated']))
            if done:
                break
        buffer.add(torch.cat(transitions))
        metrics = agent.update(buffer)
        action = agent.act(obs, t0=True)
        assert torch.isfinite(action).all()
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                assert torch.isfinite(value).all(), (key, value)
        print('Cheetah GPU planning/replay/update passed:', metrics, flush=True)


if __name__ == '__main__':
    main()
