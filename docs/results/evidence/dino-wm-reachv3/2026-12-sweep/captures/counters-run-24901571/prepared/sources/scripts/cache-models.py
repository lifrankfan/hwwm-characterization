#!/usr/bin/env python3
"""Cache pretrained assets on a network-enabled node before GPU jobs."""
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('TORCH_HOME', str(ROOT / 'data/torch'))
sys.path.insert(0, str(ROOT / 'dino_wm'))
from models.dino import DinoV2Encoder
from torchvision.models import vgg16, VGG16_Weights
from metrics.lpipsPyTorch.modules.utils import get_state_dict

DinoV2Encoder(name='dinov2_vits14', feature_key='x_norm_patchtokens')
vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
get_state_dict('vgg')
print('DINOv2 and LPIPS/VGG assets cached in', os.environ['TORCH_HOME'])
