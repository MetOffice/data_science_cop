#!/bin/bash -l
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=dscop_era5_ae_train_lightning
#SBATCH -o=dscop_era5_ae_train_lightning.out
#SBATCH -e=dscop_era5_ae_train_lightning.err
\
set -e

export START_TIME=$(date '+%Y-%m-%d %H:%M:%S')


# user directories
export REPO_ROOT=$1
export TRAINING_DATA_DIR=$2
export USER_EXP_DIR=$3
export LOG_DIR=$4
export CONDA_ENV=$5

export MLFLOW_DIR=$LOG_DIR
export MLFLOW_PORT=4455

cd $REPO_ROOT/ml_examples/era5_autoencoder/

export WEATHERBENCH_NORM_DIR=$TRAINING_DATA_DIR

# ./util/mlflow_server.sh  conda ${CONDA_ENV} ${MLFLOW_DIR} ${MLFLOW_PORT} &

export LEARNING_RATE=${LEARNING_RATE:-0.001}
export BATCH_SIZE=${BATCH_SIZE:-16}
export NUM_EPOCHS=${NUM_EPOCHS:-10}
export NUM_DATA_WORKERS=${NUM_DATA_WORKERS:-4}


conda activate ${CONDA_ENV}

python train_era5_autoencoder_lightning.py --config-path config.json --model-out-dir ${USER_EXP_DIR} --batch-size=${BATCH_SIZE} --num-epochs ${NUM_EPOCHS} --learning-rate ${LEARNING_RATE} --data-dir $WEATHERBENCH_NORM_DIR  --num-data-workers ${NUM_DATA_WORKERS} #--mlflow-url "http://localhost" --mlflow-port ${MLFLOW_PORT}

export END_TIME=$(date '+%Y-%m-%d %H:%M:%S')
echo job ran from $START_TIME to $END_TIME
echo job duration $(( $(date -d "$END_TIME" '+%s') - $(date -d "$START_TIME" '+%s') )) seconds
