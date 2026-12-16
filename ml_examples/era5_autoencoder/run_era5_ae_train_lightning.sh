#!/bin/bash -l
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=dscop_era5_ae_train
#SBATCH -o=dscop_era5_ae_train_lightning.out
#SBATCH -e=dscop_era5_ae_train_lightning.err
\
set -euo pipefail

export START_TIME=$(date '+%Y-%m-%d %H:%M:%S')


# user directories
export REPO_ROOT="$1"
export TRAINING_DATA_DIR="$2"
export USER_EXP_DIR="$3"
export LOG_DIR="$4"
export CONDA_ENV="$5"
if [[ $# -ge 6 ]]; then
  export CACHE_TYPE="$6"
  shift 6
else
  export CACHE_TYPE="none"
  shift 5
fi

export MLFLOW_DIR="$LOG_DIR"
export MLFLOW_PORT="${MLFLOW_PORT:-4455}"
export MLFLOW_URL="${MLFLOW_URL:-}"

cd "${REPO_ROOT}/ml_examples/era5_autoencoder/"

export LEARNING_RATE="${LEARNING_RATE:-0.001}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export NUM_EPOCHS="${NUM_EPOCHS:-10}"
export NUM_DATA_WORKERS="${NUM_DATA_WORKERS:-0}"


case "$CACHE_TYPE" in
  tmpdir)
    echo "copying started at $(date '+%Y-%m-%d %H:%M:%S')"
    export TMP_TRAINING_DIR="${TMPDIR:-/tmp}/training_data_${SLURM_JOB_ID:-$$}"
    mkdir -p "${TMP_TRAINING_DIR}"
    echo "using tmpdir ${TMP_TRAINING_DIR} for accelerated loading"
    cp -r "${TRAINING_DATA_DIR}/." "${TMP_TRAINING_DIR}/"
    echo "copying finished at $(date '+%Y-%m-%d %H:%M:%S')"
    export DATA_DIR="${TMP_TRAINING_DIR}"
    ;;
  none|direct)
    export DATA_DIR="${TRAINING_DATA_DIR}"
    ;;
  *)
    echo "Unsupported cache type: ${CACHE_TYPE} (expected tmpdir, direct, or none)" >&2
    exit 2
    ;;
esac

conda activate "${CONDA_ENV}"

PYTHON_ARGS=(
  --config-path config.json
  --model-out-dir "${USER_EXP_DIR}"
  --batch-size "${BATCH_SIZE}"
  --num-epochs "${NUM_EPOCHS}"
  --learning-rate "${LEARNING_RATE}"
  --data-dir "${DATA_DIR}"
  --num-data-workers "${NUM_DATA_WORKERS}"
)
if [[ "${DEV:-0}" == "1" ]]; then
  PYTHON_ARGS+=(--dev)
fi
if [[ -n "${MLFLOW_URL}" ]]; then
  PYTHON_ARGS+=(--mlflow-url "${MLFLOW_URL}" --mlflow-port "${MLFLOW_PORT}")
fi
PYTHON_ARGS+=("$@")

python train_era5_autoencoder_lightning.py "${PYTHON_ARGS[@]}"

export END_TIME="$(date '+%Y-%m-%d %H:%M:%S')"
echo "job ran from ${START_TIME} to ${END_TIME}"
echo "job duration $(( $(date -d "$END_TIME" '+%s') - $(date -d "$START_TIME" '+%s') )) seconds"
