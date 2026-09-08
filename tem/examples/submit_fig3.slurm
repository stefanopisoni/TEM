#!/usr/bin/env bash
#SBATCH --job-name=tem_fig3_pkg
#SBATCH --account=tii
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --output=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.out
#SBATCH --error=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.err

# Fig. 3 through the package rather than reproduce_fig3_full.py.
#
# Submit with the partition and wall clock chosen at the command line, since
# which one is right depends on what else is queued:
#
#   sbatch -p long_sim -t 7-00:00:00 tem/examples/submit_fig3.slurm
#   sbatch -p sim      -t 5-00:00:00 tem/examples/submit_fig3.slurm
#
# --validate runs first and is not free here: at n = 4, chi = 256 it needs
# more memory than a login node's cgroup allows (it is SIGKILLed there), so
# it belongs inside the job.  It is minutes against the run's hours, and it
# fails before the expensive part if the environment is wrong.

set -euo pipefail

readonly TEM_REPO=/nfs/users/stefano.pisoni/TEM
readonly TEM_ENV=/nfs/users/stefano.pisoni/.venvs/tem
readonly TEM_RUN_ROOT=/nfs/users/stefano.pisoni/TEM_runs
readonly RUN_DIR="${TEM_RUN_ROOT}/fig3_pkg_${SLURM_JOB_ID}"
readonly STEM="${RUN_DIR}/fig3_paper"

mkdir -p "${RUN_DIR}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${RUN_DIR}/matplotlib-cache"
mkdir -p "${MPLCONFIGDIR}"

printf 'job_id=%s host=%s started=%s\n' \
    "${SLURM_JOB_ID}" "$(hostname)" "$(date --iso-8601=seconds)"
printf 'repo=%s commit=%s\n' "${TEM_REPO}" \
    "$(git -C "${TEM_REPO}" rev-parse --short HEAD)"
printf 'run_dir=%s cpus=%s\n' "${RUN_DIR}" "${SLURM_CPUS_PER_TASK}"

cd "${TEM_REPO}"

printf '\n=== validate ===\n'
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" -m tem.examples.reproduce_fig3 --validate

printf '\n=== run ===\n'
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" -m tem.examples.reproduce_fig3 --run --stem "${STEM}"

# reproduce_fig3.py sets np.seterr(all="ignore"), so an overflow to inf or a
# nan would otherwise reach the .npz silently and only show up as a hole in
# the figure.  Check the saved arrays before calling the job a success.
printf '\n=== finiteness ===\n'
"${TEM_ENV}/bin/python" - "${STEM}.npz" <<'PY'
import sys
import numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
bad = []
for k in d.files:
    a = np.asarray(d[k])
    if a.dtype.kind in "fc" and not np.all(np.isfinite(a)):
        bad.append(f"{k}: {int((~np.isfinite(a)).sum())} non-finite of {a.size}")
print("\n".join(f"  {b}" for b in bad) if bad else "  all arrays finite")
sys.exit(1 if bad else 0)
PY

printf 'finished=%s\n' "$(date --iso-8601=seconds)"
