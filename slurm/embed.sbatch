#!/bin/bash
# GPU step for one dataset: embed documents and queries with E5, cache them in
# embedding_cache/, and time encoding. Submitted by submit_all.sh, which sets
# the job name, time limit, and memory per dataset.
#
# Usage: sbatch slurm/embed.sbatch DATASET_FOLDER [SPLIT]   (SPLIT defaults to test)
#
# Large corpora are cached in 100,000-document shards as they finish. If this
# job hits its time limit, submitting it again resumes from the last shard.

#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail
DATASET="${1:?Usage: sbatch slurm/embed.sbatch DATASET_FOLDER [SPLIT]}"
SPLIT="${2:-test}"  # which queries to embed; must match the analyze job's --split
source slurm/common.sh

nvidia-smi || true
# Fail fast if PyTorch cannot use this GPU. Seeing the GPU is not enough: if
# this PyTorch build has no code for the GPU's architecture, only running a
# computation on it shows the problem.
python - <<'EOF'
import torch
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda, "| architectures", torch.cuda.get_arch_list())
if not torch.cuda.is_available():
    raise SystemExit("No usable GPU: torch.cuda.is_available() is False")
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
print(f"GPU: {name} (compute capability {major}.{minor})")
try:
    (torch.ones(4, 4, device="cuda") @ torch.ones(4, 4, device="cuda")).sum().item()
except Exception as error:
    raise SystemExit(f"This PyTorch build cannot run on {name}: {error}. Rerun slurm/setup_env.sh.")
print("GPU check passed")
EOF

python run_nfcorpus_pca.py \
    --dataset-dir "$DATASET" \
    --split "$SPLIT" \
    --device cuda \
    --batch-size 64 \
    --embed-only

echo "Finished at $(date)"
