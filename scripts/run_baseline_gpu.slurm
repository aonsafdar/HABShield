#!/bin/bash
# Baseline: run multi_fold_evaluation.py (default ViT, nested CV) on GPU.
# Matches pattern of busi_all_models.slurm (same cluster).
#SBATCH --job-name=HABShield_baseline
#SBATCH --partition=csgpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
# #SBATCH --constraint="h100|l40s|a100"   # comment out to use V100 nodes
#SBATCH --chdir=/scratch/23207897/aon-hab/HABShield
#SBATCH --output=/scratch/23207897/aon-hab/HABShield/logs/%x_%j.out
#SBATCH --error=/scratch/23207897/aon-hab/HABShield/logs/%x_%j.err

set -euo pipefail

# ---- env (same as busi_all_models.slurm: no conda activate, explicit PY path) ----
module load anaconda3/2024.10-1
source /opt/software/el9/anaconda3/2024.10-1/etc/profile.d/conda.sh
# Create env once: conda env create -f environment.yml -p /scratch/$USER/conda-envs/habshield
PY="/scratch/$USER/conda-envs/habshield/bin/python"

# ---- paths ----
HAB_ROOT=/scratch/23207897/aon-hab/HABShield
cd "$HAB_ROOT"
mkdir -p logs output/models output/evaluation

export TORCH_HOME=/scratch/$USER/torch_cache
export HF_HOME=/scratch/$USER/hf_cache
export WANDB_PROJECT="${WANDB_PROJECT:-HABShield}"
export WANDB_MODE="${WANDB_MODE:-online}"

# Fail fast if datacubes missing
CUBES_DIR="$HAB_ROOT/data/datacubes_habnet_day10_2016_2024/datacubes_habnet_day10_2016_2024"
if [ ! -d "$CUBES_DIR" ]; then
  echo "ERROR: datacube dir not found at $CUBES_DIR" >&2
  exit 2
fi

# ---- diagnostics ----
echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node(s): $SLURM_NODELIST"
echo "When: $(date)"
echo "Python: $PY"
"$PY" -c "
import torch, sys
print('Python:', sys.version.split()[0])
print('Torch:', torch.__version__, 'CUDA:', getattr(torch.version, 'cuda', 'N/A'))
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
"
nvidia-smi || true
echo "==============="

# ---- run baseline (default ViT, no --backbone) ----
"$PY" -u multi_fold_evaluation.py

echo "=== Done at $(date) ==="
