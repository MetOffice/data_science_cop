set -e


export REPO_ROOT=$1
export TRAINING_DATADIR=$2
export MODEL_OUTPUT_DIR=$3
export EVALUATION_DIR=$4
export RESOLUTION=$5
export CONDA_ENV_NAME=$6
export EPOCH_NUM=${7:-}

echo $REPO_ROOT
cd ${REPO_ROOT}/ml_examples/climate_zones/



export JOBNAME=climate_zones_evaluation_$(date '+%Y%m%d%H%M%S')
export STD_OUT_PATH=${LOG_DIR}/${JOBNAME}.out
export STD_ERR_PATH=${LOG_DIR}/${JOBNAME}.err
echo Writing logs to $STD_OUT_PATH and $STD_ERR_PATH

sbatch -o $STD_OUT_PATH -e $STD_ERR_PATH -J ${JOBNAME} run_climate_zones_evaluation_torch.sh ${REPO_ROOT} ${TRAINING_DATADIR} ${MODEL_OUTPUT_DIR} ${EVALUATION_DIR} ${RESOLUTION} ${CONDA_ENV_NAME} ${EPOCH_NUM}

