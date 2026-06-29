#!/bin/bash
# HABShield: Granite-Geospatial-Ocean backbone with 10-channel linear probe.
# Backbone: IBM Granite-Ocean (Prithvi-EO ViT pretrained on Sentinel-3 OLCI ocean colour).
# Strategy: patch_embed unfrozen (adapts 10 MODIS bands), rest of ViT frozen.
# Model: embed_dim=512, depth=12, num_heads=8, patch_size=2, input resized to 42x42.
#SBATCH --job-name=HABShield_granite_ocean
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

# Ensure huggingface_hub is available (needed to download Granite-Ocean checkpoint)
"$PY" -c "import huggingface_hub" 2>/dev/null || "$PY" -m pip install --quiet huggingface_hub

BACKBONE="granite_ocean"

echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node(s): $SLURM_NODELIST"
echo "Backbone: $BACKBONE (10ch linear probe: patch_embed unfrozen, ViT frozen)"
echo "Model: Granite-Geospatial-Ocean (Prithvi-EO, embed_dim=512, depth=12)"
echo "When: $(date)"
"$PY" -c "
import torch, timm
print('timm:', timm.__version__)
print('Torch:', torch.__version__, 'CUDA:', getattr(torch.version, 'cuda', 'N/A'))
print('CUDA device count:', torch.cuda.device_count())
"
echo "==============="

# Granite-Ocean uses patch_size=2 → 441 tokens/image (vs DINOv2's 49).
# Quadratic attention scaling requires small batch to fit in 44GB GPU.
"$PY" -u multi_fold_evaluation.py \
    --backbone "$BACKBONE" \
    --linear_probe_10ch \
    --batch_size 8 \
    --learning_rate 5e-4 \
    --wandb_project "$WANDB_PROJECT"

echo "Completed at $(date)"
