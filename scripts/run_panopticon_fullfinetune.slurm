#!/bin/bash
# HABShield: Panopticon backbone with FULL fine-tune (all params trainable).
# Backbone: Panopticon ViT-B/14 (DINOv2-based, wavelength-aware cross-attention patch embedding).
# Strategy: All 99M params trainable (cross-attention + transformer blocks + LSTM + head).
# Model: embed_dim=768, depth=12, num_heads=12, patch_size=14, 100x100 input (no resize).
# Tokens: 7x7 = 49 per image (same as DINOv2-Large).
#SBATCH --job-name=HABShield_panopticon_ft
#SBATCH --partition=csgpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=72:00:00
#SBATCH --chdir=/scratch/23207897/aon-hab/HABShield
#SBATCH --output=/scratch/23207897/aon-hab/HABShield/logs/%x_%j.out
#SBATCH --error=/scratch/23207897/aon-hab/HABShield/logs/%x_%j.err

set -euo pipefail

module load anaconda3/2024.10-1
source /opt/software/el9/anaconda3/2024.10-1/etc/profile.d/conda.sh
PY="/scratch/$USER/conda-envs/habshield/bin/python"

HAB_ROOT=/scratch/23207897/aon-hab/HABShield
cd "$HAB_ROOT"
mkdir -p logs output/models output/evaluation

export TORCH_HOME=/scratch/$USER/torch_cache
export HF_HOME=/scratch/$USER/hf_cache
export WANDB_PROJECT="${WANDB_PROJECT:-HABShield_Benchmark}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="$HAB_ROOT/output/wandb"
mkdir -p "$WANDB_DIR"

DATACUBE_DIR="$HAB_ROOT/data/datacubes_habnet_day10_2016_2024"
if [ ! -d "$DATACUBE_DIR" ]; then
  echo "ERROR: datacube dir not found at $DATACUBE_DIR" >&2
  exit 2
fi

BACKBONE="panopticon"

echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node(s): $SLURM_NODELIST"
echo "Backbone: $BACKBONE (FULL fine-tune: all params trainable)"
echo "Model: Panopticon ViT-B/14 (DINOv2 + wavelength cross-attention, embed_dim=768, depth=12)"
echo "When: $(date)"
"$PY" -c "
import torch, timm
print('timm:', timm.__version__)
print('Torch:', torch.__version__, 'CUDA:', getattr(torch.version, 'cuda', 'N/A'))
print('CUDA device count:', torch.cuda.device_count())
try:
    import xformers
    print('xformers:', xformers.__version__)
except ImportError:
    print('xformers: not installed (Panopticon will use standard attention)')
"
echo "==============="

# Panopticon full fine-tune: all 99M params trainable.
# Full fine-tune requires storing activations + gradients for all 99M params.
# Linear probe ran fine at batch_size=64 (only 13M params had gradients).
# Full fine-tune needs ~4x more gradient memory → reduce to batch_size=16.
# DINOv2 full fine-tune used batch_size=8 on a 44GB GPU; Panopticon is smaller
# (99M vs 307M) so batch_size=16 should fit on a 32GB card.
"$PY" -u multi_fold_evaluation.py \
    --backbone "$BACKBONE" \
    --batch_size 16 \
    --wandb_project "$WANDB_PROJECT"

echo "Completed at $(date)"
