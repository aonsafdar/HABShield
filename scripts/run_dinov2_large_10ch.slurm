#!/bin/bash
# HABShield: DINOv2 large backbone with 10-channel linear probe (patch_embed unfrozen, rest frozen).
# Backbone: vit_large_patch14_dinov2.lvd142m (or vit_large_patch14_dinov2 if .lvd142m not in timm).
#SBATCH --job-name=HABShield_dinov2_10ch
#SBATCH --partition=csgpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=72:00:00
##SBATCH --constraint="h100|l40s|a100"   # comment out to use V100 nodes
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

# DINOv2 large (LVD-142M). If vit_large_patch14_dinov2.lvd142m fails in timm, use vit_large_patch14_dinov2
BACKBONE="${BACKBONE:-vit_large_patch14_dinov2.lvd142m}"

echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node(s): $SLURM_NODELIST"
echo "Backbone: $BACKBONE (10ch linear probe: patch_embed unfrozen)"
echo "When: $(date)"
"$PY" -c "
import torch, timm
print('timm:', timm.__version__)
print('Torch:', torch.__version__, 'CUDA:', getattr(torch.version, 'cuda', 'N/A'))
print('CUDA device count:', torch.cuda.device_count())
"
echo "==============="

"$PY" -u multi_fold_evaluation.py \
    --backbone "$BACKBONE" \
    --linear_probe_10ch \
    --wandb_project "$WANDB_PROJECT"

echo "Completed at $(date)"
