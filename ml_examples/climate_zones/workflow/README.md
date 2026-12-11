# Running scripts as a cylc workflow

A [Cylc workflow](https://cylc.github.io/cylc-doc/latest/html/) orchestrates batch jobs in the correct order and with the correct configuration.

The configuration is defined in the `flow.opt` file, which is supplied as an argument to the Cylc commands. The Cylc workflow can be run as follows:

```bash
cd workflow
cylc vip --workflow-name my_training_demo --set-file $PWD/flow.opt   
``` 

The particular advantage of the Cylc workflow is that it splits the training run into multiple tasks, with one task per epoch.
This makes it more suitable for submission to a Slurm cluster with a fair-use queuing policy, as used by most clusters.
It also means that the training job will not exceed queue limits for larger training jobs.

### Workflow parameters

Their are various parameters that can be varied.  The default version of the parameters are specific in the `flow.opt` file, but any parameter can be overwritten as required by adding am extra argument like `--set "MY_VAR='STRING_VALUE'"`

Info on parameters:
- `USE_GPU` - Can be `True` or `False`, specifies whether the training tasks are run on GPU. Other tasks are run on CPU nodes in all cases.
- `SPICE_GPU_PARTITION` - If `USE_GPU=True`, then this specifies which GPU partition to use, through the sbatch argument `--partition $SPICE_GPU_PARTITION`.
- `SPICE_NUM_GPUS`  - If `USE_GPU=True`, then this specifies which the number of slots in the GPU partition to use, through the sbatch argument `--gres=gpu:$SPICE_NUM_GPUS`. The number of slots available depends on the partition used, please see the user documentation for your platform (e.g. [SPICE](https://wwwspice/docs/), [JASMIN](https://help.jasmin.ac.uk/docs/batch-computing/orchid-gpu-cluster/)) to understand valid resource requests for that partition.
- `BATCH_SIZE` - The batch size to use in training. Other ML training parameters are also configurable. These are important for improving compute utilisation and model skill.
- `CONDA_ENV_NAME` - The name of the conda environment to use. If using GPUs, make sure the environment has been built with appropriate libraries to use the GPU.

    
### Workflow data

By default, all the data produced by the workflow is stored in directories managed through cylc. Specifically the data goes into the workflow shared directory which is typically found as follows (assuming `my_training_demo` is the workflow run name, and this is the first run of the workflow):
`~/cylc_run/my_training_demo/run1/share/climate_zones/`

### Known Issues

- There are sometimes transient issues relating to running a small ML flow server in the training tasks. Usually this can be resolved by retriggering the specific task in the workflow.
- If you request multiple CPU cores (e.g. `--ntasks 4` ) from a `gpum*` partition this can cause issues with multi-processing. It is recommended to use `--ntasks 1` for jobs on the `gpum*` to solve this problem. 