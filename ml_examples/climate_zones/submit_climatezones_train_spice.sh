#!/bin/bash -l
set -e


export REPO_ROOT=$1
export LOG_DIR=$2
export TRAINING_DATA_DIR=$3
export MODEL_OUTPUT_DIR=$4
export RESOLUTION=$5
export CONDA_ENV_NAME=$6

echo $REPO_ROOT
cd ${REPO_ROOT}/ml_examples/climate_zones/


export SPICE_PARTITION=${SPICE_PARTITION:=gpum}
export SPICE_NUM_GPUS=${SPICE_NUM_GPUS:=4}
export SPICE_GPU_ARGS="--partition=${SPICE_PARTITION} --gres=gpu:${SPICE_NUM_GPUS} --ntasks=1"
echo executing on partition ${SPICE_PARTITION} with ${SPICE_NUM_GPUS} GPUs

export JOBNAME=climate_zones_training_${SPICE_PARTITION}${SPICE_NUM_GPUS}_$(date '+%Y%m%d%H%M%S')
export STD_OUT_PATH=${LOG_DIR}/${JOBNAME}.out
export STD_ERR_PATH=${LOG_DIR}/${JOBNAME}.err
echo Writing logs to $STD_OUT_PATH and $STD_ERR_PATH
echo $PWD

sbatch ${SPICE_GPU_ARGS} -o $STD_OUT_PATH -e $STD_ERR_PATH -J ${JOBNAME} run_climate_zones_training.sh ${REPO_ROOT} ${LOG_DIR} ${TRAINING_DATA_DIR} ${MODEL_OUTPUT_DIR} ${RESOLUTION} ${CONDA_ENV_NAME}


