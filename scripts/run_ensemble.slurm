#!/bin/bash
# HABShield: Prediction-averaging ensemble (Panopticon LP + DINOv2-Large LP).
# Loads each fold's final checkpoint, runs inference, averages softmax probs.
# No training — pure inference, one model loaded at a time to stay within GPU memory.
#SBATCH --job-name=HABShield_ensemble
#SBATCH --partition=csgpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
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

DATACUBE_DIR="$HAB_ROOT/data/datacubes_habnet_day10_2016_2024"
if [ ! -d "$DATACUBE_DIR" ]; then
  echo "ERROR: datacube dir not found at $DATACUBE_DIR" >&2
  exit 2
fi

echo "=== Job Info ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node(s): $SLURM_NODELIST"
echo "Task: Prediction-averaging ensemble"
echo "  Component 1: Panopticon ViT-B/14 LinearProbe10ch"
echo "  Component 2: DINOv2-Large ViT-L/14 LinearProbe10ch"
echo "When: $(date)"
"$PY" -c "
import torch
print('Torch:', torch.__version__, 'CUDA:', getattr(torch.version, 'cuda', 'N/A'))
print('CUDA device count:', torch.cuda.device_count())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f'GPU: {props.name}, {props.total_memory/1e9:.1f} GB')
"
echo "==============="

# Run inference-only ensemble (models loaded one at a time)
"$PY" -u ensemble_predict.py \
    --models \
        panopticon_LinearProbe10ch \
        vit_large_patch14_dinov2_lvd142m_LinearProbe10ch \
    --ensemble_name HABNet_Ensemble_PanopticonLP_DINOv2LP_TemporalCV

echo "Completed at $(date)"
