#!/usr/bin/env bash
# Direct srun entrypoint: no persistent interactive shell after the workload.
set -euo pipefail
export SLURM_JOB_GPUS="${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:?srun must allocate a GPU}}"
exec bash "${HWWM_ROOT:?}/scripts/reach-characterize-job.sh" --allow-gpu
