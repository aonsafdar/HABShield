#!/bin/bash
# Reproduce original repo: default ViT (vit_pwee_patch16_reg1_gap_256.sbb_in1k), nested CV, no --backbone.
# Run on GPU so it finishes in reasonable time (CPU is very slow).
#SBATCH --job-name=HABShield_reproduce
#SBATCH --partition=csgpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --constraint="h100|l40s|a100"
#SBATCH --chdir=/scratch/23207897/aon-hab/HABShield
#SBATCH --output=/scratch/23207897/aon-hab/HABShield/logs/%x_%j.out
#SBATCH --error=/scratch/23207897/aon-hab/HABShield/logs/%x_%j.err

set -euo pipefail

HAB_ROOT="${HAB_ROOT:-/scratch/23207897/aon-hab/HABShield}"
cd "$HAB_ROOT"
mkdir -p logs output/models output/evaluation

module load anaconda3/2024.10-1
source /opt/software/el9/anaconda3/2024.10-1/etc/profile.d/conda.sh
PY="${HABSHIELD_PYTHON:-/scratch/$USER/conda-envs/habshield/bin/python}"
export TORCH_HOME=/scratch/$USER/torch_cache
export HF_HOME=/scratch/$USER/hf_cache
export WANDB_PROJECT="${WANDB_PROJECT:-HABShield}"
export WANDB_MODE="${WANDB_MODE:-online}"

echo "=== Reproduce original: default ViT, nested CV ==="
echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | $(date)"
$PY -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

# No --backbone => uses config default: vit_pwee_patch16_reg1_gap_256.sbb_in1k (HABNet_vit_pwee_TemporalCV)
$PY -u multi_fold_evaluation.py

echo "=== Done at $(date) ==="
