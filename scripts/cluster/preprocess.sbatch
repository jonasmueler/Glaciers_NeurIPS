#!/bin/bash -l
#SBATCH --job-name=glaciers-prep
#SBATCH --ntasks=1
#SBATCH --partition=a100mig
#SBATCH --gres=gpu:a100small:1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --output=scripts/cluster/logs/%x_%j.out
#SBATCH --error=scripts/cluster/logs/%x_%j.err
#SBATCH --export=NONE
#
# Usage: sbatch scripts/cluster/preprocess.sbatch download
#        sbatch scripts/cluster/preprocess.sbatch temporal|paper
# Downloads the scenes, or builds the NDSI stack of one split. CPU work; a MIG
# slice is enough and keeps the full A100s free for training.

unset SLURM_EXPORT_ENV
set -euo pipefail
export http_proxy=http://proxy:80 https_proxy=http://proxy:80
export PYTHONUNBUFFERED=1

cd "$WORK/Glaciers_NeurIPS_dev"
source .venv/bin/activate
DATA_ROOT=${DATA_ROOT:-$(ws_find glacier)/glaciers_neurips}
CONFIG=${CONFIG:-configs/parvati.yaml}
STEP=${1:?download, temporal or paper}

echo "=== $STEP on $(hostname) at $(date), data root $DATA_ROOT, commit $(git rev-parse --short HEAD) ==="
if [ "$STEP" = "download" ]; then
    glaciers download --config "$CONFIG" --data-root "$DATA_ROOT"
else
    glaciers preprocess --config "$CONFIG" --data-root "$DATA_ROOT" --split "$STEP"
    REG=$(python -c "from glaciers.config import load_config; print(load_config('$CONFIG').preprocess.registration)")
    cat "$DATA_ROOT/processed/$REG/${STEP}_report.json"
fi
echo "=== done at $(date) ==="
