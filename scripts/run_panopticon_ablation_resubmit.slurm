#!/bin/bash
# HABShield: Panopticon wavelength-ablation RESUBMIT for the two modes that did
# not complete in the original 360464 array (correct hit CPU fallback, constant
# landed on a slow GPU).  Same protocol/script as run_panopticon_ablation.slurm,
# differences:
#   * Tight 36 h wall (healthy GPU runs took 7-10 h; fail fast on bad nodes).
#   * Exclude sonicgpu6 -- task 0 silently fell back to CPU there.
#   * Pre-flight GPU sanity check; abort the job in seconds if no CUDA.
#   * Array is just 0-1 over (correct, constant); shuffled & random already done.
#
#SBATCH --job-name=HABShield_panopticon_wlabl_rerun
#SBATCH --partition=csgpu
# Exclude:
#  sonicgpu6  -- previous run silently fell back to CPU (CUDA driver issue).
#  sonicgpu20 -- slow GPU (L40S) + persistent contention with other jobs;
#                ~5x slower than sonicgpu12/15 in this study's runs.
#                See logs/HABShield_panopticon_wlabl_*.out for per-epoch evidence.
#SBATCH --exclude=sonicgpu6,sonicgpu20
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=36:00:00
#SBATCH --array=0-1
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

MODES=(correct constant)
MODE="${MODES[$SLURM_ARRAY_TASK_ID]}"

BACKBONE="panopticon"

echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID  Array task: $SLURM_ARRAY_TASK_ID  Mode: $MODE"
echo "Node(s): $SLURM_NODELIST"
echo "Backbone: $BACKBONE (linear_probe_10ch + wavelength_mode=$MODE)"
echo "When: $(date)"
echo "==============="

echo "=== GPU sanity check ==="
nvidia-smi || { echo "ERROR: nvidia-smi failed -- no GPU on this node, aborting" >&2; exit 3; }
"$PY" -c "import torch; assert torch.cuda.is_available(), 'torch.cuda.is_available() == False'; print('CUDA OK:', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0))" \
    || { echo "ERROR: PyTorch cannot see CUDA, aborting" >&2; exit 4; }
echo "========================="

"$PY" -u multi_fold_evaluation.py \
    --backbone "$BACKBONE" \
    --linear_probe_10ch \
    --wavelength_mode "$MODE" \
    --batch_size 16 \
    --wandb_project "$WANDB_PROJECT"

echo "Completed mode=$MODE at $(date)"
