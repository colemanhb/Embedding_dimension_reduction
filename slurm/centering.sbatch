#!/bin/bash
# Optional CPU job: compare centered and uncentered PCA for one dataset with
# run_centering.py. Needs the dataset's cached embeddings (from its embed job).
# Submitted by submit_centering.sh, which sets the time limit and memory.
#
# Usage: sbatch slurm/centering.sbatch DATASET_FOLDER [extra run_centering.py options]

#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail
DATASET="${1:?Usage: sbatch slurm/centering.sbatch DATASET_FOLDER [options]}"
shift
source slurm/common.sh

python run_centering.py --dataset-dir "$DATASET" "$@"

echo "Finished at $(date)"
