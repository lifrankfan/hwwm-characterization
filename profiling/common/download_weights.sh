#!/bin/bash
# Download the two pretrained models used by the profiling jobs. No GPU needed.

set -euo pipefail

MODEL_ROOT="${MODEL_ROOT:-/projects/bikd/models/vpal}"
DINO_DIR="${MODEL_ROOT}/dino_wm"
TDMPC2_DIR="${MODEL_ROOT}/tdmpc2"
TORCH_CACHE="${MODEL_ROOT}/torch"

install -d -m 2770 "${DINO_DIR}" "${TDMPC2_DIR}" "${TORCH_CACHE}"

if [ ! -s "${DINO_DIR}/outputs.zip" ]; then
    curl -fL -C - https://osf.io/download/xvzs4/ -o "${DINO_DIR}/outputs.zip"
fi
if [ ! -f "${DINO_DIR}/outputs/pusht/checkpoints/model_latest.pth" ]; then
    unzip -q "${DINO_DIR}/outputs.zip" -d "${DINO_DIR}"
fi

if [ ! -s "${TDMPC2_DIR}/cheetah-run-1.pt" ]; then
    curl -fL -C - \
        'https://huggingface.co/nicklashansen/tdmpc2/resolve/main/dmcontrol/cheetah-run-1.pt?download=true' \
        -o "${TDMPC2_DIR}/cheetah-run-1.pt"
fi

# The released PushT checkpoint intentionally omits its frozen DINOv2 encoder.
# Cache a Python-3.9-compatible upstream revision and its official ViT-S/14 weights.
export TORCH_HOME="${TORCH_CACHE}"
export PYTHONNOUSERSITE=1
/projects/bikd/envs/vpal/dino_wm/bin/python -c '
import torch
torch.hub._validate_not_a_forked_repo = lambda a, b, c: True
model = torch.hub.load(
    "facebookresearch/dinov2:85a24602099d397264d5b30461ad7f3bfd726ca1",
    "dinov2_vits14",
)
print("Cached DINOv2 parameters:", sum(p.numel() for p in model.parameters()))
'

printf '%s  %s\n' \
    'e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5' \
    "${DINO_DIR}/outputs/pusht/checkpoints/model_latest.pth" \
    '906924fee08bf43743b01f187db5cd9f355d717395c399f754c5ee4e4782b059' \
    "${TDMPC2_DIR}/cheetah-run-1.pt" \
    | sha256sum --check
