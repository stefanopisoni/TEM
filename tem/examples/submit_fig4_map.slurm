#!/usr/bin/env bash
#SBATCH --job-name=tem_fig4_map
#SBATCH --account=tii
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.out
#SBATCH --error=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.err

# Fig. 4 through Appendix M's algorithm: build the mitigation map as a
# standalone MPO at bond dimension 700, then apply it to the observable.
#
#   sbatch -p sim -t 2-00:00:00 --mem=500G -c 48 \
#          --export=ALL,TEM_FIG4_DEPTHS=0:40:5 tem/examples/submit_fig4_map.slurm
#   sbatch -p sim -t 4-00:00:00 --mem=500G -c 48 \
#          --export=ALL,TEM_FIG4_DEPTHS=0:100:5 tem/examples/submit_fig4_map.slurm
#
# TEM_FIG4_SVD selects the compression of the accumulating map: "rsvd" is
# Appendix P's choice and the default here, "svd" is exact.  It is not a
# detail -- measured on this circuit at n = 100, chi = 700, an exact SVD costs
# about two hours per layer (three bond-2800 products, each compressed by a
# 44800 x 2800 LAPACK SVD at every site), which is 8 days for depth 100.  The
# paper's 63 hours are rsvd's.
#
# Why the memory request is large.  quimb forms an MPO-MPO product in full
# before compressing it, so applying a bond-4 factor to the bond-700 map
# materialises bond 2800: at 100 sites that is 2800^2 x 4 x 4 x 8 bytes x 100
# ~ 100 GB in float64 for one intermediate, which is the paper's own quoted
# high-water mark (App. P).  Three such products per layer, plus the map
# itself and the previous copy, is what the request has to cover.
#
# Partition and wall clock are deliberately left to the command line: the
# right values depend on the depth being run, and a job that dies at the wall
# clock loses days.  Every depth is checkpointed to the .npz as it completes,
# so a run that is cut short is still readable up to its last depth.

set -euo pipefail

readonly TEM_REPO=/nfs/users/stefano.pisoni/TEM
readonly TEM_ENV=/nfs/users/stefano.pisoni/.venvs/tem
readonly TEM_RUN_ROOT=/nfs/users/stefano.pisoni/TEM_runs
readonly RUN_DIR="${TEM_RUN_ROOT}/fig4_map_${SLURM_JOB_ID}"
readonly STEM="${RUN_DIR}/fig4_map"
readonly DEPTHS="${TEM_FIG4_DEPTHS:-0:100:10}"
readonly CHI="${TEM_FIG4_CHI:-700}"
readonly NQUBITS="${TEM_FIG4_N:-100}"
readonly SVD="${TEM_FIG4_SVD:-rsvd}"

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
printf 'run_dir=%s cpus=%s mem=%s time=%s\n' "${RUN_DIR}" \
    "${SLURM_CPUS_PER_TASK}" "${SLURM_MEM_PER_NODE:-?}" \
    "$(squeue -j "${SLURM_JOB_ID}" -h -o %l)"
printf 'route=map n=%s chi=%s depths=%s svd=%s\n' "${NQUBITS}" "${CHI}" "${DEPTHS}" "${SVD}"

cd "${TEM_REPO}"

printf '\n=== run ===\n'
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" -m tem.examples.fig4 --run --route map --no-zne \
    --svd-method "${SVD}" \
    --n "${NQUBITS}" --chi "${CHI}" --depths "${DEPTHS}" --stem "${STEM}"

# The closed form is exact for this circuit, so the map's truncation error is
# directly measurable rather than inferred: report it instead of asserting a
# threshold, since finding out how far bond 700 gets IS the experiment.
printf '\n=== truncation ===\n'
"${TEM_ENV}/bin/python" - "${STEM}.npz" <<'PY'
import sys
import numpy as np
d = np.load(sys.argv[1], allow_pickle=False)
rel = np.abs(d["gamma_tn"] / d["gamma_exact"] - 1.0)
order = np.argsort(d["depth"])
print(f"  {'arm':>5} {'depth':>6} {'map bond':>9} {'gamma':>12} "
      f"{'closed form':>12} {'relative':>10}")
for i in order:
    print(f"  {str(d['arm'][i]):>5} {int(d['depth'][i]):>6} "
          f"{int(d['map_bond'][i]):>9} {d['gamma_tn'][i]:>12.5f} "
          f"{d['gamma_exact'][i]:>12.5f} {rel[i]:>10.2e}")
# The ZNE columns are NaN by construction when the arm is switched off, which
# is the whole point of --no-zne; everything else must be finite.
ZNE = {"zne", "zne_lo", "zne_hi"}
bad = [f"{k}: non-finite" for k in d.files
       if k not in ZNE and np.asarray(d[k]).dtype.kind in "fc"
       and not np.all(np.isfinite(np.asarray(d[k])))]
print("\n".join(f"  {b}" for b in bad) if bad else "  all arrays finite")
sys.exit(1 if bad else 0)
PY

printf 'finished=%s\n' "$(date --iso-8601=seconds)"
