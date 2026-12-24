#!/bin/bash
# Lance toute l'étude sur Ruche, le mésocentre de CentraleSupélec et Paris-Saclay.
# Depuis la racine du projet, dans $WORKDIR :  sbatch slurm/ruche.sbatch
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

# Le fichier de paramètres est recopié avec le nombre de coeurs réservés.
sed "s/^n_threads = .*/n_threads = ${SLURM_CPUS_PER_TASK}/" params.toml > "params-${SLURM_JOB_ID}.toml"

# L'environnement est installé avant, sur la frontale : uv sync --no-dev
uv run --no-sync dvf-robust all --config "params-${SLURM_JOB_ID}.toml"
