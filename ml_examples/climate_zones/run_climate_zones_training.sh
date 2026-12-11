#!/bin/bash -l
#SBATCH --job-name=cz_train
#SBATCH --output=cz_train.out
#SBATCH --error=cz_train.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#
# usage -  sbatch run_climate_zones_torch.slurm /path/to/repo/ /path/to/data/output/dir/\

set -euo pipefail

# -------- User-configurable arguments (passed to Python CLI) --------
export REPO_ROOT=$1
export LOG_DIR=$2
export TRAINING_DATA_DIR=$3
export MODEL_OUTPUT_DIR=$4
export RESOLUTION=$5
export CONDA_ENV_NAME=$6


export LEARNING_RATE=${LEARNING_RATE:-"0.001"}
export BATCH_SIZE=${BATCH_SIZE:-"32"}
export NUM_EPOCHS=${NUM_EPOCHS:-"15"}
export START_EPOCH_NUM=${START_EPOCH_NUM:-"0"}


export CONFIG_PATH=${REPO_ROOT}/ml_examples/climate_zones/config.json
export SCRIPT_DIR=${REPO_ROOT}/ml_examples/climate_zones

# -------- MLflow server configuration --------
export MLFLOW_PORT=$(( 4000 + RANDOM % 100))
export MLFLOW_HOME=${LOG_DIR}
export MLFLOW_ARTIFACTS_DIR=${MLFLOW_HOME}/artifacts
if [ ! -d ${MLFLOW_ARTIFACTS_DIR} ];then
  mkdir -p ${MLFLOW_ARTIFACTS_DIR}
fi
export MLFLOW_LOG_DIR=$SCRATCH/mlflow_logs
if [ ! -d ${MLFLOW_LOG_DIR} ];then
  mkdir $MLFLOW_LOG_DIR
fi

export MLFLOW_RUN_NAME=${MLFLOW_RUN_NAME:-cz_train_$(date +%Y%m%d_%H%M%S)}
echo using MLflow run name: ${MLFLOW_RUN_NAME}

conda activate ${CONDA_ENV_NAME}

# Ensure MLflo  w runs from this job allocation
mlflow server \
  --backend-store-uri "sqlite:///${MLFLOW_HOME}/mlflow.db" \
  --default-artifact-root "${MLFLOW_ARTIFACTS_DIR}" \
  --host 127.0.0.1 \
  --port ${MLFLOW_PORT} \
  > "${MLFLOW_LOG_DIR}/mlflow_${SLURM_JOB_ID}.log" 2>&1 &

# Give MLflow server a moment to bind before training starts
sleep 10



if [[ "$START_EPOCH_NUM" == "0" ]]; then
  echo "Starting training from scratch"
  python "${SCRIPT_DIR}/climatezones_training_torch.py" \
    --config-path "${CONFIG_PATH}" \
    --learning-rate "${LEARNING_RATE}" \
    --batch-size "${BATCH_SIZE}" \
    --num-epochs "${NUM_EPOCHS}" \
    --input-dir "${TRAINING_DATA_DIR}" \
    --output-dir "${MODEL_OUTPUT_DIR}" \
    --run-name "${MLFLOW_RUN_NAME}" \
    --resolution "${RESOLUTION}"
else
  export STARTING_CHECKPOINT="${STARTING_CHECKPOINT:=${MODEL_OUTPUT_DIR}/cz_checkpoint_$((START_EPOCH_NUM-1)).pth}"
  export OPTIMIZER_CHECKPOINT="${OPTIMIZER_CHECKPOINT:=${MODEL_OUTPUT_DIR}/cz_optimizer_$((START_EPOCH_NUM-1)).pth}"
  echo "Starting training from epoch ${START_EPOCH_NUM} using checkpoint ${STARTING_CHECKPOINT}"
  OPTIMIZER_ARGS=()
  if [[ -f "${OPTIMIZER_CHECKPOINT}" ]]; then
    echo "Restoring optimizer state from ${OPTIMIZER_CHECKPOINT}"
    OPTIMIZER_ARGS=(--optimizer-checkpoint "${OPTIMIZER_CHECKPOINT}")
  else
    echo "Optimizer checkpoint ${OPTIMIZER_CHECKPOINT} not found, a new optimizer will be initialised"
  fi
  python "${SCRIPT_DIR}/climatezones_training_torch.py" \
  --config-path "${CONFIG_PATH}" \
  --learning-rate "${LEARNING_RATE}" \
  --batch-size "${BATCH_SIZE}" \
  --num-epochs "${NUM_EPOCHS}" \
  --input-dir "${TRAINING_DATA_DIR}" \
  --output-dir "${MODEL_OUTPUT_DIR}" \
  --start-epoch-num "${START_EPOCH_NUM}" \
  --starting-checkpoint "${STARTING_CHECKPOINT}" \
  ${OPTIMIZER_ARGS[@]+"${OPTIMIZER_ARGS[@]}"} \
    --run-name "${MLFLOW_RUN_NAME}" \
    --resolution "${RESOLUTION}"

fi

