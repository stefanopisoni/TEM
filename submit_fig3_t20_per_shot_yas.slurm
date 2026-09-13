#!/usr/bin/env bash
#SBATCH --job-name=tem_fig3_per_shot
#SBATCH --account=tii
#SBATCH --partition=long_sim
#SBATCH --qos=normal
#SBATCH --nodelist=yas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --time=4-00:00:00
#SBATCH --output=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.out
#SBATCH --error=/nfs/users/stefano.pisoni/TEM_runs/slurm-%x-%j.err

set -euo pipefail

readonly TEM_REPO=/nfs/users/stefano.pisoni/TEM
readonly TEM_ENV=/nfs/users/stefano.pisoni/.venvs/tem
readonly TEM_RUN_ROOT=/nfs/users/stefano.pisoni/TEM_runs
readonly RUN_DIR="${TEM_RUN_ROOT}/figure3_t20_per_shot_${SLURM_JOB_ID}"
readonly OUTPUT_STEM="${RUN_DIR}/figure3_t20_per_shot"
readonly STEPS=20
readonly MEASURE_STEPS=1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20
readonly MEASUREMENT_PROTOCOL=per-shot

mkdir -p "${RUN_DIR}"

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
printf 'repo=%s commit=%s run_dir=%s cpus=%s memory=%s steps=%s measure_steps=%s protocol=%s\n' \
    "${TEM_REPO}" "$(git -C "${TEM_REPO}" rev-parse --short HEAD)" \
    "${RUN_DIR}" "${SLURM_CPUS_PER_TASK}" "100G" "${STEPS}" \
    "${MEASURE_STEPS}" "${MEASUREMENT_PROTOCOL}"

cd "${TEM_REPO}"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" reproduce_fig3_full.py --validate \
    --steps "${STEPS}" --measure-steps "${MEASURE_STEPS}" \
    --measurement-protocol "${MEASUREMENT_PROTOCOL}"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "${TEM_ENV}/bin/python" reproduce_fig3_full.py --run \
    --steps "${STEPS}" --measure-steps "${MEASURE_STEPS}" \
    --measurement-protocol "${MEASUREMENT_PROTOCOL}" \
    --output-stem "${OUTPUT_STEM}"

printf 'finished=%s\n' "$(date --iso-8601=seconds)"
