#!/bin/bash
# HABShield: Panopticon wavelength-ablation study.
# Same protocol as the main Panopticon LP run (linear_probe_10ch), only chn_ids
# changes per array task.  Tests whether physically meaningful wavelength
# assignment is the source of Panopticon's gain on HABShield, vs. just the
# learnable cross-attention patch_embed having capacity to fit the data.
#
# Modes:
#   0 = correct  : physically motivated MODIS wavelengths (re-run at bs=16 to
#                  match the corrupted runs; the bs=64 number remains the
#                  main-table headline AUROC for Panopticon LP)
#   1 = shuffled : same wavelength set, deterministic permutation across channels
#   2 = constant : all channels assigned 550 nm (no inter-channel discrimination)
#   3 = random   : deterministic random wavelengths in [400, 12000] nm
#
#SBATCH --job-name=HABShield_panopticon_wlabl
#SBATCH --partition=csgpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=72:00:00
#SBATCH --array=0-3
#SBATCH --chdir=/scratch/23207897/aon-hab/HABShield
#SBATCH --output=/scratch/23207897/aon-hab/HABShield/logs/%x_%A_%a.out
#SBATCH --error=/scratch/23207897/aon-hab/HABShield/logs/%x_%A_%a.err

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

MODES=(correct shuffled constant random)
MODE="${MODES[$SLURM_ARRAY_TASK_ID]}"

BACKBONE="panopticon"

echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID  Array task: $SLURM_ARRAY_TASK_ID  Mode: $MODE"
echo "Node(s): $SLURM_NODELIST"
echo "Backbone: $BACKBONE (linear_probe_10ch + wavelength_mode=$MODE)"
echo "When: $(date)"
echo "==============="

# Reduce batch size from default 64 to 16 because csgpu jobs occasionally
# land on 16 GB GPUs (the array's first run OOM'd at bs=64 on such a node).
# 16 fits all node types and barely affects LP throughput because only the
# wavelength-aware patch_embed is trainable.
"$PY" -u multi_fold_evaluation.py \
    --backbone "$BACKBONE" \
    --linear_probe_10ch \
    --wavelength_mode "$MODE" \
    --batch_size 16 \
    --wandb_project "$WANDB_PROJECT"

echo "Completed mode=$MODE at $(date)"
