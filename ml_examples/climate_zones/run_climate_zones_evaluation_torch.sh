#!/bin/bash -l
#SBATCH --job-name=cz_eval
#SBATCH --output=/data/users/%u/logs/%x.out
#SBATCH --error=/data/users/%u/logs/%x.err
#SBATCH --time=00:20:00
#SBATCH --ntasks=4
#SBATCH --mem=16G
#
# Evaluate the PyTorch climate zones model trained by climatezones_training_torch.py
# on the train/val/test splits.
#
# The model and stats.json are written to the MLflow artifacts of the training run,
# e.g. ${LOG_DIR}/artifacts/<experiment_id>/<run_id>/artifacts/
#
# Usage: sbatch run_climate_zones_evaluation_torch.sh REPO_ROOT TRAINING_DATADIR MODEL_OUTPUT_DIR EVALUATION_DIR RESOLUTION CONDA_ENV [EPOCH_NUM]
# If EPOCH_NUM is given, outputs go to EVALUATION_DIR/epoch<EPOCH_NUM> with an epoch_<EPOCH_NUM> suffix.
# TRAINING_DATADIR contains ML-ready CSVs; MODEL_OUTPUT_DIR contains model artifacts.
# The five values can alternatively be supplied as exported environment variables.
# Python options after these arguments override config.json defaults, for example:
#   --resolution 0.5 --evaluation-dir /path/to/results

set -euo pipefail

if [[ ${1:-} == --help ]]; then
  echo "Usage: $0 REPO_ROOT EXP_DIR TRAINING_DATADIR MODEL_OUTPUT_DIR EVALUATION_DIR RESOLUTION CONDA_ENV [EPOCH_NUM]"
  exit 0
fi

export REPO_ROOT=$1
export TRAINING_DATADIR=$2
export MODEL_OUTPUT_DIR=$3
export EVALUATION_DIR=$4
export RESOLUTION=$5
export CONDA_ENV=$6
export EPOCH_NUM=${7:-}

export SCRIPT_DIR="${REPO_ROOT}/ml_examples/climate_zones"
export CONFIG_PATH="${CONFIG_PATH:-${SCRIPT_DIR}/config.json}"

if [[ -n $EPOCH_NUM ]]; then
    echo evaluating epoch ${EPOCH_NUM}
    export EPOCH_ARG="--epoch-num ${EPOCH_NUM}"
else
    echo final assessment
    export EPOCH_ARG=""
fi

echo running evaluation with environment ${CONDA_ENV}
conda activate ${CONDA_ENV}

python "${SCRIPT_DIR}/climatezones_evaluation_torch.py" \
  --config-path "${CONFIG_PATH}" \
  --training-data-dir "${TRAINING_DATADIR}" \
  --model-output-dir "${MODEL_OUTPUT_DIR}" \
  --evaluation-dir "${EVALUATION_DIR}" \
  --resolution "${RESOLUTION}" \
  ${EPOCH_ARG}
