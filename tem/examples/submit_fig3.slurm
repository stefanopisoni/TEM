#!/usr/bin/env bash
#SBATCH --job-name=tem_fig3_pkg
#SBATCH --account=tii
#SBATCH --partition=long_sim
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --time=3-00:00:00
#SBATCH --output=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.out
#SBATCH --error=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.err
#
# Fig. 3 of arXiv:2307.11740 through the package alone -- no reproduce_fig3_full.py.
#
#   TEM_FIG3_PROTOCOL=per-shot    sbatch tem/examples/submit_fig3.slurm
#   TEM_FIG3_PROTOCOL=fixed-basis sbatch tem/examples/submit_fig3.slurm
#
# The paper fixes Q = 300 measurement configurations of M = 10^4 shots but does
# not say what is held fixed inside a configuration.  The two readings are
# different experiments and both are run:
#
#   fixed-basis  one basis string per configuration, held for its M shots.
#                Only Q = 300 basis strings are ever seen.
#   per-shot     every qubit's basis redrawn per shot; the groups are just a
#                partition.  Reaches Q*M = 3e6 basis strings.
#
# Reference timings for the equivalent runs, 32 cpus, ~3 GB resident:
# fixed-basis 2d08h, per-shot 1d21h.  Hence long_sim and a 3-day request.
#
# The exact contracted moments are computed at every measured step regardless
# of protocol, so a single run yields both what Eq. (B.3) reports and what the
# variance actually is.  That comparison is the point of the run.

set -euo pipefail

readonly TEM_REPO=/nfs/users/stefano.pisoni/TEM
readonly TEM_ENV=/nfs/users/stefano.pisoni/.venvs/tem
readonly TEM_RUN_ROOT=/nfs/users/stefano.pisoni/TEM_runs
readonly PROTOCOL="${TEM_FIG3_PROTOCOL:-per-shot}"
readonly STEPS="${TEM_FIG3_STEPS:-20}"
readonly MEASURE="${TEM_FIG3_MEASURE:-1:20}"
readonly RUN_DIR="${TEM_RUN_ROOT}/fig3_pkg_${PROTOCOL}_${SLURM_JOB_ID}"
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
printf 'protocol=%s steps=%s measure=%s\n' "${PROTOCOL}" "${STEPS}" "${MEASURE}"

cd "${TEM_REPO}"

# The dense oracle first: it is minutes against the run's days, and it fails
# loudly if the environment gets the conventions or the dtype wrong.
printf '\n=== dense checks (n = 4) ===\n'
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" -m tem.tests.test_dense

# --validate needs more memory than a login node's cgroup allows, so it runs
# here rather than before submission.
printf '\n=== configuration (n = 10) ===\n'
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" -m tem.examples.reproduce_fig3 --validate

printf '\n=== run ===\n'
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" -m tem.examples.reproduce_fig3 --run \
    --steps "${STEPS}" --measure-steps "${MEASURE}" \
    --protocol "${PROTOCOL}" --stem "${STEM}"

# np.seterr(all="ignore") is set in the runner, so a NaN would otherwise reach
# the figure silently.  Check the saved columns before calling this a success.
printf '\n=== integrity ===\n'
"${TEM_ENV}/bin/python" - "${STEM}.npz" <<'PY'
import json
import sys
import numpy as np

d = np.load(sys.argv[1], allow_pickle=False)
bad = []
for k in d.files:
    a = np.asarray(d[k])
    if a.dtype.kind in "fc":
        # overhead_exact is nan at t = 0 by construction; nothing else may be.
        finite = np.isfinite(a)
        if k in ("overhead_exact", "overhead_b3", "overhead_b3_lo",
                 "overhead_b3_hi", "bond_m", "k_visible_b3"):
            finite = finite | (np.arange(a.size) == 0)
        if not np.all(finite):
            bad.append(f"{k}: {int((~finite).sum())} non-finite of {a.size}")
meta = json.loads(str(d["provenance_json"]))
print(f"  commit      {meta['git_commit'][:12]} dirty={meta['git_dirty']}")
print(f"  dtype/BLAS  {meta['ptm_dtype']} / {meta['blas_name']}")
print(f"  protocol    {meta['b3_mode']}  Q={meta['b3_q']} M={meta['b3_m']}")
print(f"  frame       {meta['frame']}")
print(f"  steps       {meta['measure_steps']}")
if meta["ptm_dtype"] != "float64":
    bad.append(f"ran in {meta['ptm_dtype']}, not float64")
tr = np.abs(np.asarray(d["trace"]) - 1.0).max()
print(f"  max |Tr-1|  {tr:.2e}")
if tr > 1e-3:
    bad.append(f"trace drifted by {tr:.2e}")
print("\n".join(f"  {b}" for b in bad) if bad else "  all checks passed")
sys.exit(1 if bad else 0)
PY

printf 'finished=%s\n' "$(date --iso-8601=seconds)"
