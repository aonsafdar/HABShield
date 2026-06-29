#!/bin/bash
# HABShield benchmark: run multiple backbones (same pattern as busi_all_models.slurm).
#SBATCH --job-name=HABShield_benchmark
#SBATCH --partition=csgpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=72:00:00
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
export WANDB_PROJECT="${WANDB_PROJECT:-HABShield_Benchmark}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="$HAB_ROOT/output/wandb"
mkdir -p "$WANDB_DIR"

# Fail fast if datacubes missing
DATACUBE_DIR="$HAB_ROOT/data/datacubes_habnet_day10_2016_2024"
if [ ! -d "$DATACUBE_DIR" ]; then
  echo "ERROR: datacube dir not found at $DATACUBE_DIR" >&2
  exit 2
fi

# ---- diagnostics ----
echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node(s): $SLURM_NODELIST"
echo "When: $(date)"
echo "Python: $PY"
"$PY" - <<'PY'
import torch, sys, os
try:
    import timm
    print("timm:", timm.__version__)
except ImportError:
    print("timm: not installed")
print("Python:", sys.version.split()[0])
print("Torch:", torch.__version__, "CUDA:", getattr(torch.version, "cuda", "N/A"))
print("WANDB_PROJECT:", os.environ.get("WANDB_PROJECT"))
print("CUDA device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}:", torch.cuda.get_device_name(i))
PY
nvidia-smi || true
echo "==============="

# ---- Backbones ----
BACKBONES=(
    "resnet50"
    "resnet101"
    "vit_tiny_patch16_224"
    "vit_small_patch16_224"
    "vit_base_patch16_224"
    "vit_pwee_patch16_reg1_gap_256.sbb_in1k"
    "convnext_tiny"
    "convnext_small"
    "convnext_base"
    "vit_small_patch16_224.dino"
    "vit_base_patch16_224.dino"
)

for ARCH in "${BACKBONES[@]}"; do
    echo ""
    echo "=========================================="
    echo "Starting backbone: $ARCH"
    echo "Time: $(date)"
    echo "=========================================="
    export WANDB_RUN_NAME="HABNet_${ARCH}_TemporalCV"
    "$PY" -u multi_fold_evaluation.py \
        --backbone "$ARCH" \
        --wandb_project "$WANDB_PROJECT"
    echo ""
    echo "Completed backbone: $ARCH at $(date)"
    echo "=========================================="
done

echo ""
echo "=========================================="
echo "All backbones completed!"
echo "Final time: $(date)"
echo "=========================================="
