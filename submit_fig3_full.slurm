#!/usr/bin/env bash
#SBATCH --job-name=tem_fig3
#SBATCH --account=tii
#SBATCH --partition=long_sim
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=7-00:00:00
#SBATCH --output=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.out
#SBATCH --error=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.err

set -euo pipefail

readonly TEM_REPO=/nfs/users/stefano.pisoni/TEM
readonly TEM_ENV=/nfs/users/stefano.pisoni/.venvs/tem
readonly TEM_RUN_ROOT=/nfs/users/stefano.pisoni/TEM_runs
readonly RUN_DIR="${TEM_RUN_ROOT}/figure3_${SLURM_JOB_ID}"

mkdir -p "${RUN_DIR}"

# Keep all numerical libraries within the CPUs granted by Slurm.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${RUN_DIR}/matplotlib-cache"
if [[ -n "${SLURM_TMPDIR:-}" ]]; then
    export NUMBA_CACHE_DIR="${SLURM_TMPDIR}/numba-tem"
else
    export NUMBA_CACHE_DIR="${TEM_RUN_ROOT}/numba-cache"
fi
mkdir -p "${MPLCONFIGDIR}" "${NUMBA_CACHE_DIR}"

printf 'job_id=%s host=%s started=%s\n' \
    "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)"
printf 'repo=%s run_dir=%s cpus=%s\n' \
    "${TEM_REPO}" "${RUN_DIR}" "${SLURM_CPUS_PER_TASK}"

cd "${TEM_REPO}"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" reproduce_fig3_full.py --run \
    --output-stem "${RUN_DIR}/figure3_full_reproduction"

printf 'finished=%s\n' "$(date --iso-8601=seconds)"
