"""
Granite-Geospatial-Ocean backbone wrapper for HABNet.

Loads the IBM Granite-Geospatial-Ocean foundation model (Prithvi-EO architecture)
pretrained on Sentinel-3 OLCI ocean colour data (17 bands: 16 OLCI + SST),
and wraps it as a feature extractor compatible with the HABNet pipeline.

Architecture: ViT (embed_dim=512, depth=12, num_heads=8, patch_size=2, img_size=42)
Pretrained on 512k ocean colour images at ~300m resolution.
Reference: https://huggingface.co/ibm-granite/granite-geospatial-ocean
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer

GRANITE_OCEAN_CFG = {
    'img_size': 42,
    'patch_size': 2,
    'pretrained_in_chans': 17,
    'embed_dim': 512,
    'depth': 12,
    'num_heads': 8,
    'mlp_ratio': 4.0,
    'hf_repo': 'ibm-granite/granite-geospatial-ocean',
    'hf_filename': 'checkpoint.pt',
}


def _remap_prithvi_to_timm(state_dict: dict, in_channels: int) -> dict:
    """Remap Prithvi-EO MAE checkpoint keys to timm VisionTransformer format.

    Handles:
    - Stripping 'encoder.' prefix
    - Dropping decoder/mask_token weights
    - Conv3d → Conv2d patch_embed weight (squeeze temporal dim)
    - Channel adaptation for patch_embed when in_channels != 17
    """
    remapped = {}
    for k, v in state_dict.items():
        if k.startswith('encoder.'):
            k = k[len('encoder.'):]

        if 'decoder' in k or '_dec' in k or k == 'mask_token':
            continue

        if k == 'patch_embed.proj.weight':
            # Prithvi Conv3d: (embed_dim, C_pretrained, 1, pH, pW) → Conv2d: (embed_dim, C, pH, pW)
            if v.dim() == 5:
                v = v.squeeze(2)
            pretrained_chans = v.shape[1]
            if pretrained_chans != in_channels:
                new_w = torch.zeros(v.shape[0], in_channels, *v.shape[2:])
                nn.init.kaiming_normal_(new_w, mode='fan_out', nonlinearity='linear')
                copy_chans = min(in_channels, pretrained_chans)
                new_w[:, :copy_chans] = v[:, :copy_chans]
                v = new_w

        remapped[k] = v

    return remapped


class GraniteOceanBackbone(nn.Module):
    """Granite-Geospatial-Ocean ViT encoder wrapped as a HABNet-compatible backbone.

    Input is resized to 42x42 to match pretrained positional embeddings,
    then processed through the ViT encoder with global average pooling.
    Output: (B, 512) feature vector per image.
    """

    def __init__(self, in_channels: int = 10, img_size: Tuple[int, int] = (100, 100)):
        super().__init__()
        cfg = GRANITE_OCEAN_CFG
        self.pretrained_size = (cfg['img_size'], cfg['img_size'])
        self.num_features = cfg['embed_dim']

        self.vit = VisionTransformer(
            img_size=cfg['img_size'],
            patch_size=cfg['patch_size'],
            in_chans=in_channels,
            embed_dim=cfg['embed_dim'],
            depth=cfg['depth'],
            num_heads=cfg['num_heads'],
            mlp_ratio=cfg['mlp_ratio'],
            num_classes=0,
            global_pool='avg',
        )

        self._load_pretrained(in_channels)

    def _load_pretrained(self, in_channels: int):
        from huggingface_hub import hf_hub_download

        cfg = GRANITE_OCEAN_CFG
        ckpt_path = hf_hub_download(
            repo_id=cfg['hf_repo'],
            filename=cfg['hf_filename'],
        )
        raw = torch.load(ckpt_path, map_location='cpu')
        mapped = _remap_prithvi_to_timm(raw, in_channels)

        missing, unexpected = self.vit.load_state_dict(mapped, strict=False)
        loaded = len(mapped) - len(unexpected)
        print(f"Granite-Ocean: loaded {loaded} params, "
              f"{len(missing)} missing (pos_embed/cls_token OK if listed), "
              f"{len(unexpected)} unexpected")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) → (B, 512)"""
        if x.shape[-2:] != self.pretrained_size:
            x = F.interpolate(x, size=self.pretrained_size,
                              mode='bilinear', align_corners=False)
        return self.vit(x)
