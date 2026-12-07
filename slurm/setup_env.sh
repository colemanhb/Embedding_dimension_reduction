#!/bin/bash
# One-time setup on a BYU ORC login node (not in a job):
#
#   bash slurm/setup_env.sh
#
# Creates the "pca-retrieval" conda environment, installs the Python
# packages, and downloads the E5 model into .hf_cache/ inside the project so
# compute nodes can load it without internet access. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."

module purge
module load miniforge3
eval "$(conda shell.bash hook)"

ENV_NAME=pca-retrieval
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" python=3.11
fi
conda activate "$ENV_NAME"
pip install --upgrade pip

# Install PyTorch built for CUDA 12.6 before anything else. The default Linux
# wheels (CUDA 13) no longer include GPU code for older cards such as ORC's
# Tesla P100s (compute capability 6.0), so jobs that land on them fail with
# "no kernel image is available for execution on the device". The CUDA 12.6
# build covers P100 through H100/H200 (compute capability 6.0-9.0). If an
# older setup run installed a different build, replace it.
TORCH_INDEX=https://download.pytorch.org/whl/cu126
if [[ "$(python -c 'import torch; print(torch.version.cuda)' 2>/dev/null || true)" != "12.6" ]]; then
    pip uninstall -y torch || true
    pip install torch --index-url "$TORCH_INDEX"
fi
pip install -r requirements.txt
python -c "import torch; print('PyTorch', torch.__version__, 'built for CUDA', torch.version.cuda, '| GPU architectures:', torch.cuda.get_arch_list())"

export HF_HOME="$PWD/.hf_cache"
# Download the model and check that it loads, on the CPU. Login nodes may have
# a GPU that is busy or reserved, and trying to use it fails with
# "CUDA-capable device(s) is/are busy or unavailable". Hiding the GPU here
# avoids that; jobs get their own GPU.
CUDA_VISIBLE_DEVICES="" python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/e5-large-v2', device='cpu'); print('Model downloaded to', '$HF_HOME')"

echo "Setup complete. Submit jobs with: bash slurm/submit_all.sh"
