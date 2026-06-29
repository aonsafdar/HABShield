"""Panopticon backbone wrapper for HABNet.

Loads the Panopticon any-sensor foundation model (DINOv2-based ViT-B/14 with
wavelength-aware cross-attention patch embedding) and wraps it as a feature
extractor compatible with the HABNet pipeline.

Architecture: ViT-B/14, embed_dim=768, depth=12, num_heads=12, patch_size=14
Pretrained on: 2.4B patches from 15+ satellites (fMoW, SatlasPretrain,
    MMEarth, SpectralEarth) via DINOv2 self-supervised objective.
Input: Arbitrary spectral channels identified by wavelength (nm).
Reference: https://github.com/Panopticon-FM/panopticon
"""

from typing import Tuple

import torch
import torch.nn as nn

# Modes for the wavelength-ablation study.  All modes share Panopticon weights
# and the same training protocol; only the chn_ids tensor differs.
#
# - 'correct'  : physically meaningful MODIS wavelengths (default, main result)
# - 'shuffled' : same set of wavelengths, deterministic permutation across the
#                10 input channels.  Tests whether the *assignment* matters,
#                holding the wavelength distribution constant.
# - 'constant' : all channels mapped to a single wavelength (550 nm).  Removes
#                inter-channel spectral discrimination entirely.
# - 'random'   : deterministic random wavelengths in [400, 12000] nm, no
#                relation to MODIS.  Stronger corruption than 'shuffled'.
WAVELENGTH_MODES = ('correct', 'shuffled', 'constant', 'random')
ABLATION_SEED = 0

# MODIS channel → wavelength (nm) mapping for Panopticon's wavelength-aware
# cross-attention patch embedding.  Spectral bands use their center wavelength.
# Derived products use physically-motivated proxy wavelengths that place them
# in distinct regions of the sinusoidal wavelength encoding space.
#
# Channel order matches HABShield datacube (see data/Datacube_README.md).
MODIS_CHANNEL_WAVELENGTHS = [
    1600,    # 0: Bathymetry — SWIR proxy, well separated from visible bands
    680,     # 1: Chl-a (Aqua) — chlorophyll fluorescence peak ~680 nm
    412,     # 2: Rrs_412
    443,     # 3: Rrs_443
    488,     # 4: Rrs_488
    531,     # 5: Rrs_531
    555,     # 6: Rrs_555
    580,     # 7: PAR — midpoint of PAR range (400–700 nm), avoids Rrs overlap
    11000,   # 8: SST — thermal infrared ~11 µm
    685,     # 9: Chl-a (Terra) — offset from Aqua to keep distinguishable
]

PANOPTICON_CFG = {
    'hub_repo': 'Panopticon-FM/panopticon',
    'hub_model': 'panopticon_vitb14',
    'embed_dim': 768,
    'patch_size': 14,
}


def _build_wavelengths(in_channels: int, mode: str) -> list:
    """Return the chn_ids list for a given wavelength-ablation mode.

    Determinism is essential: across folds we want identical chn_ids so the
    ablation isolates the wavelength-mapping effect, not run-to-run noise.
    """
    base = MODIS_CHANNEL_WAVELENGTHS[:in_channels]
    if mode == 'correct':
        return list(base)
    if mode == 'constant':
        return [550] * in_channels  # mid-visible, anonymous channels
    rng = torch.Generator().manual_seed(ABLATION_SEED)
    if mode == 'shuffled':
        perm = torch.randperm(in_channels, generator=rng).tolist()
        return [base[i] for i in perm]
    if mode == 'random':
        # Uniform over a wide optical-to-thermal range, distinct from MODIS bands.
        return torch.randint(400, 12001, (in_channels,), generator=rng).tolist()
    raise ValueError(f"Unknown wavelength_mode: {mode!r}")


class PanopticonBackbone(nn.Module):
    """Panopticon ViT-B/14 encoder wrapped as a HABNet-compatible backbone.

    Converts tensor input (B, C, H, W) to Panopticon's dict-based interface
    {'imgs': Tensor, 'chn_ids': Tensor} with MODIS wavelength encoding.

    100×100 input is processed natively — patch_size=14 produces 7×7 = 49 tokens
    (same count as DINOv2-Large), discarding only 2 edge pixels per dimension
    via convolution stride.  No input resizing is needed (unlike Granite-Ocean).

    Output: (B, 768) L2-normalized CLS token per image.
    """

    def __init__(
        self,
        in_channels: int = 10,
        img_size: Tuple[int, int] = (100, 100),
        wavelength_mode: str = 'correct',
    ):
        super().__init__()
        if wavelength_mode not in WAVELENGTH_MODES:
            raise ValueError(
                f"wavelength_mode must be one of {WAVELENGTH_MODES}, got {wavelength_mode!r}"
            )
        cfg = PANOPTICON_CFG
        self.num_features = cfg['embed_dim']
        self.in_channels = in_channels
        self.wavelength_mode = wavelength_mode

        wavelengths = _build_wavelengths(in_channels, wavelength_mode)
        self.register_buffer(
            'chn_ids',
            torch.tensor(wavelengths, dtype=torch.long).unsqueeze(0),  # (1, C)
        )

        self.panopticon = torch.hub.load(
            cfg['hub_repo'],
            cfg['hub_model'],
            trust_repo=True,
        )

        n_params = sum(p.numel() for p in self.panopticon.parameters())
        n_pe = sum(
            p.numel() for n, p in self.panopticon.named_parameters()
            if 'patch_embed' in n
        )
        patches_h = img_size[0] // cfg['patch_size']
        patches_w = img_size[1] // cfg['patch_size']
        print(
            f"Panopticon: loaded {n_params:,} params "
            f"(patch_embed: {n_pe:,}), "
            f"input {img_size[0]}×{img_size[1]} → "
            f"{patches_h}×{patches_w} = {patches_h * patches_w} patches, "
            f"{in_channels} channels with wavelength encoding "
            f"[mode={wavelength_mode}, chn_ids={wavelengths}]"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) → (B, 768)"""
        x_dict = {
            'imgs': x,
            'chn_ids': self.chn_ids.expand(x.shape[0], -1),
        }
        return self.panopticon(x_dict)
