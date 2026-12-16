#!/bin/bash -l
set -euo pipefail

export REPO_ROOT="$1"
export TRAINING_DATA_DIR="$2"
export USER_EXP_DIR="$3"
export LOG_DIR="$4"
export CONDA_ENV="$5"
export CACHE_TYPE="${6:-none}"

cd "${REPO_ROOT}/ml_examples/era5_autoencoder/"

export SPICE_PARTITION="${SPICE_PARTITION:-gpum}"
export SPICE_NUM_GPUS="${SPICE_NUM_GPUS:-4}"
SPICE_GPU_ARGS=(
  "--partition=${SPICE_PARTITION}"
  "--gres=gpu:${SPICE_NUM_GPUS}"
  "--ntasks=1"
  "--mem=0"
)
echo "executing on partition ${SPICE_PARTITION} with ${SPICE_NUM_GPUS} GPUs"

export JOBNAME="era5_ae_train_${SPICE_PARTITION}${SPICE_NUM_GPUS}_$(date '+%Y%m%d%H%M%S')"
export STD_OUT_PATH="${LOG_DIR}/${JOBNAME}.out"
export STD_ERR_PATH="${LOG_DIR}/${JOBNAME}.err"
echo "Writing logs to ${STD_OUT_PATH} and ${STD_ERR_PATH}"

sbatch "${SPICE_GPU_ARGS[@]}" \
  -o "${STD_OUT_PATH}" \
  -e "${STD_ERR_PATH}" \
  -J "${JOBNAME}" \
  run_era5_ae_train_lightning.sh \
  "${REPO_ROOT}" "${TRAINING_DATA_DIR}" "${USER_EXP_DIR}" \
  "${LOG_DIR}" "${CONDA_ENV}" "${CACHE_TYPE}"
