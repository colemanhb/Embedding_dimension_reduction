#!/bin/bash
# Optional CPU job: test whether PCA-1024 differs significantly from the original embeddings, with
# significance_test.py. Needs the dataset's cached embeddings (from its embed job).
# Submitted by submit_significance.sh, which sets the time limit and memory.
#
# Usage: sbatch slurm/significance.sbatch DATASET_FOLDER [extra significance_test.py options]

#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail
DATASET="${1:?Usage: sbatch slurm/significance.sbatch DATASET_FOLDER [options]}"
shift
source slurm/common.sh

python significance_test.py --dataset-dir "$DATASET" "$@"

echo "Finished at $(date)"
