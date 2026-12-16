#!/bin/bash -l
set -e

export REPO_ROOT=$1 # path top the root of the dscop repo on disk
export LOG_DIR=$2 # directory where logs will be written (must have write permission), includes MLflow output
export TRAINING_DATA_DIR=$3 # location of the ml ready training data
export MODEL_OUTPUT_DIR=$4 # location where model checkpoints will be written (must have write permission)
export RESOLUTION=$5 # resolution of the data to use for training options=[1.0, 0.5, 0.1]
export CONDA_ENV_NAME=$6 # name of or path to the conda environment to use for training

cd "${REPO_ROOT}/ml_examples/climate_zones/"

export SPICE_PARTITION=${SPICE_PARTITION:=gpum}
export SPICE_NUM_GPUS=${SPICE_NUM_GPUS:=4}
export SPICE_GPU_ARGS="--partition=${SPICE_PARTITION} --gres=gpu:${SPICE_NUM_GPUS} --ntasks=1"
echo "executing on partition ${SPICE_PARTITION} with ${SPICE_NUM_GPUS} GPUs"

export JOBNAME="cz_lightning_train_${SPICE_PARTITION}${SPICE_NUM_GPUS}_$(date '+%Y%m%d%H%M%S')"
export STD_OUT_PATH="${LOG_DIR}/${JOBNAME}.out"
export STD_ERR_PATH="${LOG_DIR}/${JOBNAME}.err"

echo "Writing logs to ${STD_OUT_PATH} and ${STD_ERR_PATH}"

sbatch ${SPICE_GPU_ARGS} \
  -o "${STD_OUT_PATH}" \
  -e "${STD_ERR_PATH}" \
  -J "${JOBNAME}" \
  run_climate_zones_train_lightning.sh \
  "${REPO_ROOT}" "${LOG_DIR}" "${TRAINING_DATA_DIR}" \
  "${MODEL_OUTPUT_DIR}" "${RESOLUTION}" "${CONDA_ENV_NAME}"

