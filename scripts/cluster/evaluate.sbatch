#!/bin/bash -l
#SBATCH --job-name=glaciers-eval
#SBATCH --ntasks=1
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=scripts/cluster/logs/%x_%j.out
#SBATCH --error=scripts/cluster/logs/%x_%j.err
#SBATCH --export=NONE
#
# Usage: sbatch scripts/cluster/evaluate.sbatch temporal|paper
# Evaluates the persistence baseline on the test set of one split.

unset SLURM_EXPORT_ENV
set -euo pipefail
export http_proxy=http://proxy:80 https_proxy=http://proxy:80
export PYTHONUNBUFFERED=1

cd "$WORK/Glaciers_NeurIPS_dev"
source .venv/bin/activate
DATA_ROOT=${DATA_ROOT:-$(ws_find glacier)/glaciers_neurips}
CONFIG=${CONFIG:-configs/parvati.yaml}
SPLIT=${1:?temporal or paper}

glaciers evaluate --config "$CONFIG" --data-root "$DATA_ROOT" --split "$SPLIT" --model persistence
