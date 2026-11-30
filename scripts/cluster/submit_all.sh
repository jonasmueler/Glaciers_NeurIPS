#!/bin/bash
# Submits the whole pipeline as a chain of jobs:
#   download -> preprocess (temporal, paper) -> persistence + 3 seeds of SA-LSTM-H per split.
# Run from the repository root on alex: bash scripts/cluster/submit_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p scripts/cluster/logs

dl=$(sbatch --parsable scripts/cluster/preprocess.sbatch download)
echo "download: $dl"
for split in temporal paper; do
    prep=$(sbatch --parsable --dependency=afterok:$dl scripts/cluster/preprocess.sbatch "$split")
    ev=$(sbatch --parsable --dependency=afterok:$prep scripts/cluster/evaluate.sbatch "$split")
    tr=$(sbatch --parsable --dependency=afterok:$prep --array=0-2 scripts/cluster/train.sbatch "$split" sa_lstm)
    echo "$split: preprocess $prep, persistence $ev, train $tr (seeds 0-2)"
done
