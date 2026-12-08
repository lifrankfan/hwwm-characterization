#!/usr/bin/env python3
"""One real DINO-WM forward/backward update on CPU, using a small Reach dataset."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "data/torch"))
sys.path.insert(0, str(ROOT / "dino_wm"))

import hydra
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=ROOT / "data/reach-v3-smoke")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    with hydra.initialize_config_dir(config_dir=str(ROOT / "dino_wm/conf"), version_base="1.2"):
        cfg = hydra.compose(config_name="train_reach", overrides=[
            "num_hist=1", "env.num_workers=0", f"env.dataset.data_path={args.data_path.resolve()}",
        ])
    datasets, _ = hydra.utils.call(cfg.env.dataset, num_hist=cfg.num_hist,
                                  num_pred=cfg.num_pred, frameskip=cfg.frameskip)
    obs, action, _ = next(iter(DataLoader(datasets["train"], batch_size=1)))
    encoder = hydra.utils.instantiate(cfg.encoder).cpu().eval()
    encoder.requires_grad_(False)
    proprio = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=4, emb_dim=cfg.proprio_emb_dim)
    action_encoder = hydra.utils.instantiate(cfg.action_encoder, in_chans=4, emb_dim=cfg.action_emb_dim)
    predictor = hydra.utils.instantiate(cfg.predictor, num_patches=(cfg.img_size // 16) ** 2,
                                        num_frames=cfg.num_hist,
                                        dim=encoder.emb_dim + proprio.emb_dim + action_encoder.emb_dim)
    model = hydra.utils.instantiate(cfg.model, encoder=encoder, proprio_encoder=proprio,
                                    action_encoder=action_encoder, predictor=predictor, decoder=None,
                                    proprio_dim=proprio.emb_dim, action_dim=action_encoder.emb_dim,
                                    concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat,
                                    num_proprio_repeat=cfg.num_proprio_repeat).cpu()
    assert next(model.parameters()).device.type == "cpu"
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=cfg.training.predictor_lr)
    before = predictor.pos_embedding.detach().clone()
    output = model(obs, action)
    loss = output[3]
    assert torch.isfinite(loss), "Non-finite loss"
    loss.backward()
    assert all(param.grad is None for param in encoder.parameters()), "Frozen encoder received gradients"
    assert all(param.grad is None or torch.isfinite(param.grad).all() for param in trainable)
    optimizer.step()
    assert not torch.equal(before, predictor.pos_embedding), "Predictor parameters did not update"
    model.eval()
    with torch.no_grad():
        initial = {key: value[:, :1] for key, value in obs.items()}
        predicted, _ = model.rollout(initial, torch.zeros(1, 3, 4))
        assert predicted["visual"].shape[1] == 4
        assert torch.isfinite(predicted["visual"]).all()
    (ROOT / "outputs").mkdir(exist_ok=True)
    output_dir = Path(tempfile.mkdtemp(prefix="reach-v3-cpu-smoke-", dir=str(ROOT / "outputs")))
    (output_dir / "checkpoints").mkdir()
    checkpoint = output_dir / "checkpoints/model_latest.pth"
    # This is a one-update compatibility fixture, not a trained reaching model.
    torch.save({"epoch": 0, "predictor": predictor, "action_encoder": action_encoder,
                "proprio_encoder": proprio}, checkpoint)
    (output_dir / "hydra.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    (output_dir / "SMOKE_ONLY.txt").write_text("One CPU update; not a trained reaching policy.\n")
    print(f"CPU DINO-WM update and rollout passed; loss={loss.item():.6f}")
    print(f"SMOKE_CHECKPOINT={checkpoint}")


if __name__ == "__main__":
    main()
