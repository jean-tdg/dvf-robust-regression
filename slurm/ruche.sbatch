#!/bin/bash
# Run the whole study on Ruche, the CentraleSupélec and Paris-Saclay cluster.
# From the project root, in $WORKDIR:  sbatch slurm/ruche.sbatch
#SBATCH --job-name=dvf-robust
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${WORKDIR}/.cache/uv"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# Copy the parameter file with the number of reserved cores.
sed "s/^n_threads = .*/n_threads = ${SLURM_CPUS_PER_TASK}/" params.toml > "params-${SLURM_JOB_ID}.toml"

# Install the environment first, on the login node: uv sync --no-dev
uv run --no-sync dvf-robust all --config "params-${SLURM_JOB_ID}.toml"
