#!/bin/bash
# CPU step for one dataset: load the cached embeddings, run the accuracy sweep
# (original, PCA, random removal), measure computational cost, and write all
# CSVs, plots, and metadata to results/<dataset>/. Submitted by submit_all.sh,
# which starts it only after the dataset's embed job succeeds and sets the
# time limit and memory per dataset.
#
# Usage: sbatch slurm/analyze.sbatch DATASET_FOLDER [extra run_nfcorpus_pca.py options]
#
# No GPU: everything after embedding runs on the CPU, and the cost
# measurements should all come from the same kind of hardware.

#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail
DATASET="${1:?Usage: sbatch slurm/analyze.sbatch DATASET_FOLDER [options]}"
shift
source slurm/common.sh

# Record the CPU, since the timing results depend on it.
lscpu | grep -E "Model name|^CPU\(s\)" || true

python run_nfcorpus_pca.py --dataset-dir "$DATASET" "$@"

echo "Finished at $(date)"
