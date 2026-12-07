# Shared setup for the Slurm job scripts. Sourced, not run directly.
#
# BYU ORC recommends starting job scripts with `module purge`, because a job
# otherwise inherits whatever modules the submitting shell had loaded.

cd "${SLURM_SUBMIT_DIR:?Submit jobs with slurm/submit_all.sh from the project folder}"

module purge
module load miniforge3
eval "$(conda shell.bash hook)"
conda activate pca-retrieval

# The model was downloaded into the project by setup_env.sh. Compute nodes may
# not have internet access, so never try to reach the Hugging Face Hub here.
export HF_HOME="$PWD/.hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Let NumPy/BLAS use exactly the cores Slurm gave this job, so timings are
# reproducible and the job does not oversubscribe a shared node.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "Job ${SLURM_JOB_ID:-?} on $(hostname) at $(date); ${OMP_NUM_THREADS} CPU threads"
