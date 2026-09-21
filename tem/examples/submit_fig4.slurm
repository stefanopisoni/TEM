#!/usr/bin/env bash
#SBATCH --job-name=tem_fig4
#SBATCH --account=tii
#SBATCH --partition=sim
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.out
#SBATCH --error=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.err

# Fig. 4 of arXiv:2307.11740: 100 qubits, depth 0 to 100, chi = 700, 3e5 shots.
#
#   sbatch tem/examples/submit_fig4.slurm
#
# The request is deliberately small.  The paper spent 63 hours and ~100 GB on
# the depth-100 point because Appendix M builds the mitigation map as a
# standalone MPO, independently of the observable.  Applied to the observable
# instead, a Clifford circuit under Pauli noise keeps B = M^dag(A) a single
# Pauli string -- bond 1 -- so the same physics costs minutes and megabytes.
# The run records the bond it actually reaches, so that claim is checkable in
# the output rather than taken on trust here.

set -euo pipefail

readonly TEM_REPO=/nfs/users/stefano.pisoni/TEM
readonly TEM_ENV=/nfs/users/stefano.pisoni/.venvs/tem
readonly TEM_RUN_ROOT=/nfs/users/stefano.pisoni/TEM_runs
readonly RUN_DIR="${TEM_RUN_ROOT}/fig4_${SLURM_JOB_ID}"
readonly STEM="${RUN_DIR}/fig4_paper"
readonly DEPTHS="${TEM_FIG4_DEPTHS:-0:100:5}"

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
printf 'run_dir=%s cpus=%s depths=%s\n' \
    "${RUN_DIR}" "${SLURM_CPUS_PER_TASK}" "${DEPTHS}"

cd "${TEM_REPO}"

printf '\n=== dense checks (n = 4) ===\n'
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" -m tem.tests.test_stabiliser

printf '\n=== configuration (n = 100) ===\n'
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" -m tem.examples.fig4 --validate

printf '\n=== run ===\n'
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" -m tem.examples.fig4 --run \
    --depths "${DEPTHS}" --stem "${STEM}"

# The mitigated arm is exact here, so a non-finite entry or a bond that hit
# the cap means the run is not what it claims to be.  Check before calling it
# a success rather than discovering it in the figure.
printf '\n=== integrity ===\n'
"${TEM_ENV}/bin/python" - "${STEM}.npz" <<'PY'
import sys
import numpy as np
d = np.load(sys.argv[1], allow_pickle=False)
bad = []
for k in d.files:
    a = np.asarray(d[k])
    if a.dtype.kind in "fc" and not np.all(np.isfinite(a)):
        bad.append(f"{k}: {int((~np.isfinite(a)).sum())} non-finite of {a.size}")
rel = np.abs(d["gamma_tn"] / d["gamma_exact"] - 1.0).max()
if rel > 1e-6:
    bad.append(f"gamma_tn vs closed form: max relative {rel:.2e}")
if int(d["max_bond"].max()) > 8:
    bad.append(f"vec(B) reached bond {int(d['max_bond'].max())}")
print(f"  gamma agreement  max relative {rel:.2e}")
print(f"  vec(B) max bond  {int(d['max_bond'].max())}")
print("\n".join(f"  {b}" for b in bad) if bad else "  all checks passed")
sys.exit(1 if bad else 0)
PY

printf 'finished=%s\n' "$(date --iso-8601=seconds)"
