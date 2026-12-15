# Climate Zones ML tutorial

![climate_zones](https://upload.wikimedia.org/wikipedia/commons/thumb/3/32/K%C3%B6ppen-Geiger_Climate_Classification_Map_%281980%E2%80%932016%29_no_borders.png/1920px-K%C3%B6ppen-Geiger_Climate_Classification_Map_%281980%E2%80%932016%29_no_borders.png) 
The climate of different areas of the world is classified into types based on the Köppen-Geiger scheme. As the 
climate changes, some areas may change climate classification. In this series of tutorial notebooks and scripts, we 
will learn how to build a machine learning pipeline by building a model to predict the climate zone of a location from 
key climate means and indicators. We will also look at how climate models predict shifts in climate-zone classifications
as the climate changes in the future.

The tutorial also demonstrates different ways of running training and related ML tasks, through notebooks and scripts, on CPUs and GPUs, interactively or batch submission.

# Notebooks - Tutorial Pathway

- [Data Exploration](climatezones_data_exploration.ipynb)
- [Building a Training Pipeline](climatezones_training_pipeline.ipynb)
- [Predictions and Visualisations](climatezones_inference_evaluation.ipynb)
- [Model Evaluation](climatezones_evaluation.ipynb)
- [Training in PyTorch](climatezones_training_torch.ipynb)

Additional notebook — demonstrating functionality that is not part of the main learning pathway:
- [Data Preparation](climatezones_data_prep.ipynb)

# Running in batch mode

In addition to the tutorial notebooks, Python script versions of the files are also provided. These primarily demonstrate
how to run the code on various platforms with access to more resources, as is often needed for larger ML training jobs.
The scripts differ from the notebooks because they focus only on the PyTorch implementation. This library can scale to
use GPUs effectively, unlike scikit-learn, which is used for instructional purposes. Consequently, the notebooks and
scripts are not directly comparable.

This tutorial presents several ways to run the tutorial:
* Run the Python script directly. This requires setting up the elements expected by the script.
* Use the `run_*` scripts to run from the command line on the current host.
* Use the `submit*` scripts to submit the job to a Slurm cluster.
* Use the Cylc workflow in `workflow` to run the training script as a Cylc workflow.

### Files

- Python Scripts
  - `climatezones_data_prep.py`: Python script for preparing the training data from the downloaded climate-zone NetCDF files.
  - `climatezones_training_torch.py`: Refactored Python script with `main()` and CLI arguments.
  - `climatezones_evaluation.py`: Python script for evaluating the output of the training script.
- Batch Scripts
  - `run_climatezones_data_prep.sh`: Batch script for `sbatch` that takes the downloaded climate-zone NetCDF files and creates the tabular, ML-ready data for training.
  - `run_climatezones_training.sh`: Batch script for `sbatch` that starts MLflow and runs training.
  - `run_climatezones_evaluation.sh`: Batch script for `sbatch` that evaluates the output of the training script.
- Cylc Workflow
  - `workflow/flow.cylc`: Workflow for running the training script as a Cylc workflow.
  - `workflow/flow.opt`: Workflow options for running the Cylc workflow.

## Python CLI arguments

```bash
python climatezones_training_torch.py \
  --config-path /path/to/config.json \
  --learning-rate 0.001 \
  --batch-size 16 \
  --num-epochs 10
```

Each epoch writes `cz_checkpoint_{epoch}.pth` (full model) and `cz_optimizer_{epoch}.pth` (epoch, model state and
Adam optimizer state). To resume training, pass `--starting-checkpoint`, `--start-epoch-num` and optionally
`--optimizer-checkpoint` to restore the optimizer state; if omitted, a new optimizer is initialised.
`run_climate_zones_training.sh` passes the optimizer checkpoint automatically when it exists.

## SLURM batch submission

To submit to a Slurm cluster, you can use `sbatch` directly to submit a `run_*` script, or use the `submit_*` scripts,
which perform setup for you. These scripts take various command-line arguments to enable portability.

Typical usage is:
```bash
./submit_climate_zones_train_torch $REPO_ROOT $EXP_DIR $TRAINING_DATADIR $MODEL_OUTPUT_DIR $CONDA_ENV
```

where the five positional arguments are:
1. `REPO_ROOT` - The root of the repository, which contains the `ml_examples/climate_zones` directory.
2. `EXP_DIR` - The experiment directory, which contains the model output and evaluation output directories.
3. `TRAINING_DATADIR` - The directory containing the training data, which is created by the data preparation script.
4. `MODEL_OUTPUT_DIR` - The directory to which the model output is written.
5. `CONDA_ENV` - The name of the Conda environment to use.

Check the specific submit script for the arguments it takes, as these may differ slightly.

To execute a workflow through the Slurm submission scripts, run the scripts in the following order:
1. `submit_climate_zones_data_prep.sh` - Prepare the training data.
2. `submit_climate_zones_train_torch.sh` - Run the training script.
3. `submit_climate_zones_evaluation.sh` - Run the evaluation script.

By default, the data preparation and evaluation scripts use CPU nodes on SPICE, while the training script submits to GPU nodes.

## Running as a Cylc workflow

See the `[workflow readme file](workflow/README.md) for more info on the cylc workflow that runs all the scripts together.

## Environments

This tutorial has been tested on the SciTools ML community environment, which can be accessed as follows:
- Met Office:
  - From the command line: Load the module with `module load scitools/community/ml`.
  - In JupyterHub: select the `ml-0.1.0 Python` kernel for each notebook.
- Other platforms: Create a Conda environment based on the [SciTools ML YAML file](https://github.com/MetOffice/ssstack/blob/main/environments/ml-0.1.0.yml)

An alternative smaller environment is available in this repo at `environments/requirements_pytorch.yml`.

To run training on a GPU, you will need to tell Conda to use the GPU version of PyTorch. This happens automatically when building the environment in an environment with a GPU, but **this is not recommended** as it is not a good use of limited GPU resources. Instead, you build on a standard CPU node and specify an environment variable telling conda to use a CUDA version in building the environment, as shown in this example:

```
export CONDA_OVERRIDE_CUDA=13.4
conda env create --file environments.yml
```

The `environments/build_spice_gpu.sh` script shows how to build an environment on a CPU node that will be able to use the GPU.

The scripts in this tutorial include a print statement to show whether they are using the CPU or GPU, so check this output to confirm that the script is using the GPU correctly. An example python command to check this is `torch.cude.is_available()`.




