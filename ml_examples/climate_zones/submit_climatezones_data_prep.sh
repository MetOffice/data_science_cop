set -e


export REPO_ROOT=$1
export LOG_DIR=$2
export OUTPUT_DIR=$3
export RESOLUTION=$4
export CONDA_ENV_NAME=$5

echo $REPO_ROOT
cd ${REPO_ROOT}/ml_examples/climate_zones/

export JOBNAME=climate_zones_data_prep_$(date '+%Y%m%d%H%M%S')
export STD_OUT_PATH=${LOG_DIR}/${JOBNAME}.out
export STD_ERR_PATH=${LOG_DIR}/${JOBNAME}.err
echo Writing logs to $STD_OUT_PATH and $STD_ERR_PATH

sbatch -o $STD_OUT_PATH -e $STD_ERR_PATH -J ${JOBNAME} run_climate_zones_data_prep.sh ${REPO_ROOT} ${LOG_DIR} ${OUTPUT_DIR} ${RESOLUTION} ${CONDA_ENV_NAME}

