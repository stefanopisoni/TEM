#!/usr/bin/env bash
#SBATCH --job-name=ssp_learning
#SBATCH --account=tii
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.out
#SBATCH --error=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.err

# The SSP learning study on QRC: Steps 1-2 (ssp_learning/run_learning.py,
# the default), Step 3 (SSP_SCRIPT=run_shots.py) or the model-mismatch tests
# (SSP_SCRIPT=run_mismatch.py) or the end-to-end protocol with TEM
# (SSP_SCRIPT=run_protocol.py).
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
#   sbatch -p sim -t 04:00:00 --mem=32G -c 32 \
#          --export=ALL,SSP_SCRIPT=run_shots.py \
#          ssp_learning/submit_ssp_learning.slurm
#
# One worker process per CPU, each single-threaded.  Results go to
# ${SSP_RUN_DIR}/step12.json (step3.json, mismatch.json), written after
# every finished job; the script resumes from that file, so a resubmission
# with the same SSP_RUN_DIR continues where the previous job stopped.  The run
# directory is seeded with the repository's results file, if there is one, to
# skip the jobs already done.
# SSP_GROUPS (space separated), empty = all: main n5 scaling generator for
# run_learning.py; lindblad markov for run_shots.py; cross corrot nonssp for
# run_mismatch.py; tem fig3 fig4 scale bond for run_protocol.py.
# Memory: the dense Choi matrices of the main/n5 groups need ~1.5 GB per
# worker at N = 5; the generator group needs well under 1 GB per worker.

set -euo pipefail

readonly TEM_REPO="${SSP_REPO:-${SLURM_SUBMIT_DIR}}"
readonly TEM_ENV=/nfs/users/stefano.pisoni/.venvs/tem
readonly RUN_DIR="${SSP_RUN_DIR:-/nfs/users/stefano.pisoni/TEM_runs/ssp_learning}"
readonly SCRIPT="${SSP_SCRIPT:-run_learning.py}"
case "${SCRIPT}" in
    run_learning.py) readonly RESULT=step12.json ;;
    run_shots.py)    readonly RESULT=step3.json ;;
    run_mismatch.py) readonly RESULT=mismatch.json ;;
    run_protocol.py) readonly RESULT=protocol.json ;;
    *) echo "unknown SSP_SCRIPT=${SCRIPT}" >&2; exit 1 ;;
esac

mkdir -p "${RUN_DIR}"
if [[ ! -f "${RUN_DIR}/${RESULT}" && -f "${TEM_REPO}/ssp_learning/results/${RESULT}" ]]; then
    cp "${TEM_REPO}/ssp_learning/results/${RESULT}" "${RUN_DIR}/${RESULT}"
fi

export SSP_RESULTS="${RUN_DIR}/${RESULT}"
export SSP_WORKERS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg

printf 'job_id=%s host=%s started=%s script=%s workers=%s groups=%s repo=%s commit=%s\n' \
    "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)" "${SCRIPT}" \
    "${SSP_WORKERS}" "${SSP_GROUPS:-all}" "${TEM_REPO}" \
    "$(git -C "${TEM_REPO}" rev-parse --short HEAD)"

cd "${TEM_REPO}/ssp_learning"
# shellcheck disable=SC2086
srun --ntasks=1 --cpus-per-task="${SSP_WORKERS}" \
    "${TEM_ENV}/bin/python" -W ignore "${SCRIPT}" ${SSP_GROUPS:-}

printf 'finished=%s\n' "$(date --iso-8601=seconds)"
