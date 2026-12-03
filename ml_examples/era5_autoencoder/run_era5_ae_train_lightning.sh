#!/bin/bash -l
#SBATCH --partition=orchid
#SBATCH --account=orchid
#SBATCH --qos=orchid
#SBATCH --gres=gpu:1
#SBATCH --time=08:50:00
#SBATCH --ntasks=16
#SBATCH --mem=64G
#SBATCH --job-name=dscop_era5_ae_train

set -e


# user directories
export REPO_ROOT=$1
export TRAINING_DATA_DIR=$2
export USER_EXP_DIR=$3
export LOG_DIR=$4
export CONDA_ENV=$5

#uncomment these lines if you do not have a user directory yet
# mkdir $USER_DIR
# mkdir $USER_EXP_DIR

export MLFLOW_DIR=$LOG_DIR
export MLFLOW_PORT=4455

cd $REPO_ROOT/ml_examples/era5_autoencoder/

export WEATHERBENCH_NORM_DIR=$TRAINING_DATA_DIR

# ./util/mlflow_server.sh  conda ${CONDA_ENV} ${MLFLOW_DIR} ${MLFLOW_PORT} &

export LEARNING_RATE=0.001
export BATCH_SIZE=16
export NUM_EPOCHS=10

conda activate ${CONDA_ENV}

python train_era5_autoencoder_lightning.py --config-path config.json --model-out-dir ${USER_EXP_DIR} --batch-size=${BATCH_SIZE} --num-epochs ${NUM_EPOCHS} --learning-rate ${LEARNING_RATE} --data-dir $WEATHERBENCH_NORM_DIR  # --mlflow-url "http://localhost" --mlflow-port ${MLFLOW_PORT}

echo cleaning cache dir $DATA_CACHE_DIR
rm -rf $DATA_CACHE_DIR
