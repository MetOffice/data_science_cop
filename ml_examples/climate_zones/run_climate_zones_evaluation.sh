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
# Usage: sbatch run_climate_zones_evaluation.sh REPO_ROOT EXP_DIR TRAINING_DATADIR MODEL_OUTPUT_DIR CONDA_ENV [Python options...]
# TRAINING_DATADIR contains ML-ready CSVs; MODEL_OUTPUT_DIR contains model artifacts.
# The five values can alternatively be supplied as exported environment variables.
# Python options after these arguments override config.json defaults, for example:
#   --resolution 0.5 --evaluation-dir /path/to/results

set -euo pipefail

if [[ ${1:-} == --help ]]; then
  echo "Usage: $0 REPO_ROOT EXP_DIR TRAINING_DATADIR MODEL_OUTPUT_DIR CONDA_ENV [Python options...]"
  exit 0
fi

export REPO_ROOT=${1:-${REPO_ROOT:-}}
export EXP_DIR=${2:-${EXP_DIR:-}}
export TRAINING_DATADIR=${3:-${TRAINING_DATADIR:-${TRAINING_DATA_DIR:-}}}
export MODEL_OUTPUT_DIR=${4:-${MODEL_OUTPUT_DIR:-}}
export CONDA_ENV=${5:-${CONDA_ENV:-}}
: "${REPO_ROOT:?Supply REPO_ROOT as argument 1 or an environment variable}"
: "${EXP_DIR:?Supply EXP_DIR as argument 2 or an environment variable}"
: "${TRAINING_DATADIR:?Supply TRAINING_DATADIR as argument 3 or an environment variable}"
: "${MODEL_OUTPUT_DIR:?Supply MODEL_OUTPUT_DIR as argument 4 or an environment variable}"
: "${CONDA_ENV:?Supply CONDA_ENV as argument 5 or an environment variable}"
if (( $# >= 5 )); then
  shift 5
else
  set --
fi

export SCRIPT_DIR="${REPO_ROOT}/ml_examples/climate_zones"
export CONFIG_PATH="${CONFIG_PATH:-${SCRIPT_DIR}/config.json}"

conda activate "${CONDA_ENV}"

python "${SCRIPT_DIR}/climatezones_evaluation.py" \
  --config-path "${CONFIG_PATH}" \
  --exp-dir "${EXP_DIR}" \
  --training-data-dir "${TRAINING_DATADIR}" \
  --model-output-dir "${MODEL_OUTPUT_DIR}" \
  "$@"
