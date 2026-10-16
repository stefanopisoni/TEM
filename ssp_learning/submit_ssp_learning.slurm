#!/usr/bin/env bash
#SBATCH --job-name=ssp_learning
#SBATCH --account=tii
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.out
#SBATCH --error=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.err

# Steps 1-2 of the SSP learning study (ssp_learning/run_learning.py) on QRC.
#
# Submit from the root of a checkout of the branch to run, e.g. a separate
# worktree, so that the shared checkout used by other jobs is not touched:
#
#   git -C /nfs/users/stefano.pisoni/TEM worktree add \
#       /nfs/users/stefano.pisoni/TEM_ssp feat/ssp-learning
#   cd /nfs/users/stefano.pisoni/TEM_ssp
#   sbatch -p sim -t 06:00:00 --mem=16G -c 16 \
#          --export=ALL,SSP_GROUPS=generator \
#          ssp_learning/submit_ssp_learning.slurm
#
# One worker process per CPU, each single-threaded.  Results go to
# ${SSP_RUN_DIR}/step12.json, written after every finished job; the script
# resumes from that file, so a resubmission with the same SSP_RUN_DIR
# continues where the previous job stopped.  Seed the run directory with the
# repository's results/step12.json to skip the jobs already done locally.
# SSP_GROUPS (space separated): main n5 scaling generator; empty = all.
# Memory: the dense Choi matrices of the main/n5 groups need ~1.5 GB per
# worker at N = 5; the generator group needs well under 1 GB per worker.

set -euo pipefail

readonly TEM_REPO="${SSP_REPO:-${SLURM_SUBMIT_DIR}}"
readonly TEM_ENV=/nfs/users/stefano.pisoni/.venvs/tem
readonly RUN_DIR="${SSP_RUN_DIR:-/nfs/users/stefano.pisoni/TEM_runs/ssp_learning}"

mkdir -p "${RUN_DIR}"
if [[ ! -f "${RUN_DIR}/step12.json" ]]; then
    cp "${TEM_REPO}/ssp_learning/results/step12.json" "${RUN_DIR}/step12.json"
fi

export SSP_RESULTS="${RUN_DIR}/step12.json"
export SSP_WORKERS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg

printf 'job_id=%s host=%s started=%s workers=%s groups=%s repo=%s commit=%s\n' \
    "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)" \
    "${SSP_WORKERS}" "${SSP_GROUPS:-all}" "${TEM_REPO}" \
    "$(git -C "${TEM_REPO}" rev-parse --short HEAD)"

cd "${TEM_REPO}/ssp_learning"
# shellcheck disable=SC2086
srun --ntasks=1 --cpus-per-task="${SSP_WORKERS}" \
    "${TEM_ENV}/bin/python" -W ignore run_learning.py ${SSP_GROUPS:-}

printf 'finished=%s\n' "$(date --iso-8601=seconds)"
