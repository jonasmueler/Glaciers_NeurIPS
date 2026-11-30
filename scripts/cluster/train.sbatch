#!/bin/bash -l
#SBATCH --job-name=glaciers-train
#SBATCH --ntasks=1
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=scripts/cluster/logs/%x_%A_%a.out
#SBATCH --error=scripts/cluster/logs/%x_%A_%a.err
#SBATCH --export=NONE
#
# Usage: sbatch --array=0-2 scripts/cluster/train.sbatch temporal|paper [model]
# Trains one seed per array task (seed = array index), then evaluates the best
# checkpoint on the test set; W&B gets losses per epoch and the test metrics.

unset SLURM_EXPORT_ENV
set -euo pipefail
export http_proxy=http://proxy:80 https_proxy=http://proxy:80
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$WORK/Glaciers_NeurIPS_dev"
source .venv/bin/activate
DATA_ROOT=${DATA_ROOT:-$(ws_find glacier)/glaciers_neurips}
CONFIG=${CONFIG:-configs/parvati.yaml}
SPLIT=${1:?temporal or paper}
MODEL=${2:-sa_lstm}
SEED=${SLURM_ARRAY_TASK_ID:-0}

echo "=== train $MODEL on $SPLIT, seed $SEED, $(hostname), $(date), commit $(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
glaciers train --config "$CONFIG" --data-root "$DATA_ROOT" --split "$SPLIT" --seed "$SEED" --model "$MODEL"
echo "=== done at $(date) ==="
