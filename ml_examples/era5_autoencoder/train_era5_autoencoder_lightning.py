#!/usr/bin/env python
# coding: utf-8



import pathlib
import os
import datetime
import json
import re
import functools
import argparse

import numpy 
import xarray

import matplotlib
import matplotlib.pyplot
import cartopy.crs

import sklearn
import sklearn.preprocessing
import sklearn.tree

import mlflow

import torch
import lightning

import scores

def get_platform_dir(select_platform, config):
    try:
        root_path = pathlib.Path(config['default_dirs'][select_platform]) / 'weatherbench'
    except KeyError:
        root_path = pathlib.Path(os.environ['HOME']) / 'weatherbench'
    return root_path

def get_config(config_path):
    with open (config_path,'r') as tutorial_config:
        tutorial_config = json.load(tutorial_config)
    return tutorial_config

def setup_mlflow(mlflow_url, mlflow_port, exp_name):
    mlflow_server_uri = f'{mlflow_url}:{mlflow_port}'

    print(f'connecting to mlflow server {mlflow_server_uri}')

    mlflow.set_tracking_uri(mlflow_server_uri)

    mlflow.pytorch.autolog()

    if mlflow.get_experiment_by_name(exp_name) is None:
        exp_id = mlflow.create_experiment(exp_name)
    current_experiment = mlflow.get_experiment_by_name(exp_name)
    return mlflow_server_uri, current_experiment
    

class WeatherbenchDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, time_period, variables, levels, is_train=True):
        self._is_train=is_train
        self._variables = variables
        self._levels = levels

        self._ds_norm = xarray.open_zarr(data_dir)
        self._ds_norm = self._ds_norm.loc[{'time':slice(*time_period)}]
        self._ds_norm = self._ds_norm[self._variables]
        self._ds_norm = self._ds_norm.loc[dict(level=self._levels)]

        self._time_list = (self._ds_norm[ list(self._ds_norm.keys())[0] ]['time'].values)
        self.num_channels = len(self._ds_norm.data_vars)*len(self._ds_norm['level'])

    def __len__(self):
        return len(self._time_list)

    def __getitem__(self, idx):
        selected_time = self._ds_norm.time[idx].values
        select_ds = self._ds_norm.loc[{'time': selected_time}]
        if type(idx) == int:
            reshape_args = (self.num_channels, len(select_ds['lat']),len(select_ds['lon']) )
        else:
            reshape_args = (-1, self.num_channels, len(select_ds['lat']),len(select_ds['lon']) )
        select_array = numpy.stack(
            [select_ds[v1].to_numpy() for v1 in select_ds.data_vars],
            axis=1).reshape(reshape_args)


        select_tensor = torch.tensor(
            select_array,
            dtype=torch.float32,
        )
        return select_tensor

def create_data_loaders(wb_arco_path, var_subset, pl_subset, batch_size, train_interval, val_interval, num_data_workers, dev=False):
    """
    """
    wb_train_ds = WeatherbenchDataset(wb_arco_path, 
                                      (train_interval[0], train_interval[1]),                        
                                      is_train=True,
                                      variables = var_subset,
                                      levels=pl_subset,
                                     )
    wb_val_ds = WeatherbenchDataset(wb_arco_path, 
                                    (val_interval[0], val_interval[1]),
                                    is_train=False,
                                    variables = var_subset,
                                    levels=pl_subset,
                                   )

    print(f'num channels: {wb_train_ds.num_channels}')
    print(f'length train: {len(wb_train_ds)}; length validation: {len(wb_val_ds)}')

    # dev mode: train on only the first 100 samples for a short epoch
    if dev:
        train_loader_ds = torch.utils.data.Subset(wb_train_ds,
                                                  range(min(100, len(wb_train_ds))))
        val_loader_ds = torch.utils.data.Subset(wb_val_ds, range(min(10, len(wb_val_ds))))
        print(f'dev mode: training on {len(train_loader_ds)} samples')
    else:
        train_loader_ds = wb_train_ds
        val_loader_ds = wb_val_ds

    wb_train_loader = torch.utils.data.DataLoader(train_loader_ds,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               num_workers=num_data_workers,
                                              )
    
    wb_val_loader = torch.utils.data.DataLoader(val_loader_ds,
                                             batch_size=batch_size,
                                             shuffle=False,
                                             num_workers=num_data_workers,
                                            )
    return (wb_train_ds, wb_train_loader, wb_val_ds, wb_val_loader)


class Era5AutoEncoder(lightning.LightningModule):
    def __init__(self, num_channels, loss_function, learning_rate, optimiser, max_pool=False):
        super().__init__()
        self.num_channels = num_channels
        self._learning_rate = learning_rate
        self._optimiser_class = optimiser

        self._latent_array_dims = (-1, 32, 8, 16)
        self._prelatent_size = functools.reduce(lambda a, b: a * b, self._latent_array_dims[1:])
        self._latent_size = 500

        self._encoder = self._get_encoder(max_pool)
        self._decoder = self._get_decoder()

        self._loss_function = loss_function

    def _get_encoder(self, max_pool):
        encoder = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=self.num_channels,
                            out_channels=16,
                            kernel_size=3,
                            padding=1,
                            stride=2,
                            ),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=16,
                            out_channels=32,
                            kernel_size=3,
                            padding=1,
                            stride=2,
                            ),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(self._prelatent_size, self._latent_size),
            torch.nn.ReLU(),
        )
        return encoder

    def _get_decoder(self):
        """
        """
        decoder = torch.nn.Sequential(
            torch.nn.Linear(self._latent_size, self._prelatent_size, ),
            torch.nn.Unflatten(dim=1, unflattened_size=self._latent_array_dims[1:]),
            torch.nn.ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=2, stride=2),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(in_channels=16, out_channels=self.num_channels, kernel_size=2, stride=2),
        )
        return decoder

    def forward(self, x):
        # Get latent representation
        if x.ndim == 3:
            x = x.unsqueeze(0)
        latent = self._encoder(x)

        # Reconstruct input
        reconstructed = self._decoder(latent)

        return reconstructed

    def training_step(self, batch, batch_idx):
        x = batch
        y_pred = self(x)
        batch_train_loss = self._loss_function(y_pred, x)
        self.log('train_loss', batch_train_loss)
        return batch_train_loss

    def validation_step(self, batch, batch_idx):
        x = batch
        y_pred = self(x)
        batch_val_loss = self._loss_function(y_pred, x)
        self.log('val_loss', batch_val_loss)

    def test_step(self, batch, batch_idx):
        x = batch
        y_pred = self(x)
        batch_test_loss = self._loss_function(y_pred, x)
        self.log('test_loss', batch_test_loss)

    def predict_step(self, batch, batch_idx):
        x = batch
        y_pred = self(x)
        return pred

    def configure_optimizers(self):
        optimizer = self._optimiser_class(
            self.parameters(),
            self._learning_rate
        )
        return optimizer


def run_training(train_ds, train_loader, val_ds, val_loader, num_epochs, learning_rate, num_channels, batch_size, current_exp=None, checkpoint_dir=None, optimizer=torch.optim.Adam) :
    # ae_model = Era5AutoEncoder(train_ds.num_channels, True)
    loss_function = torch.nn.L1Loss()

    ae_model = Era5AutoEncoder(train_ds.num_channels,
                               loss_function=loss_function,
                               optimiser=optimizer,
                               learning_rate=learning_rate,
                               max_pool=False)


    print('num parameters',sum(p.numel() for p in ae_model.parameters() if p.requires_grad))

    if current_exp is not None:
        with mlflow.start_run(experiment_id=current_exp.experiment_id) as current_run:
            ae_model =  run_train_loop(
                                       ae_model,
                                       train_loader,
                                       val_loader,
                                       num_epochs,
                                       batch_size,
                                       checkpoint_dir,
                                       use_mlflow=True,
                                       )
    else:
        ae_model =  run_train_loop(ae_model,
                                   train_loader,
                                   val_loader,
                                   num_epochs,
                                   batch_size,
                                   checkpoint_dir,
                                   use_mlflow=False,
                                   )

    return ae_model
        
    

def run_train_loop(ae_model,  train_loader, val_loader, num_epochs, batch_size, checkpoint_dir,use_mlflow=False):
    train_start_dt = datetime.datetime.now()

    if use_mlflow:
        mlflow.log_param('num_epochs',num_epochs)
        mlflow.log_param('batch_size',batch_size)

    monitor_target = 'val_loss'
    # %%
    checkpoint_callback = lightning.pytorch.callbacks.ModelCheckpoint(dirpath=checkpoint_dir,
                                                                      save_top_k=3,
                                                                      monitor=monitor_target,
                                                                      )
    # need to set this so that on SLURM we don't get errors from the interaction between lightning and the MIG partitioning
    os.environ.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")
    
    trainer = lightning.Trainer(
        max_epochs=num_epochs,
        callbacks=[checkpoint_callback],
    )
    trainer.fit(
        model=ae_model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )

    return ae_model

def plot_sample_prediction(select_ds, ae_model, out_dir):
    """
    Create a new DataArray to contain the model predictions, which can then subsequnetly use the xarray plotting interface
    """
    pred_da = xarray.DataArray(select_ds._ds_norm['temperature'][2].sel(level=850))
    pred_arr = ae_model.forward(select_ds[2].unsqueeze(0)).detach().numpy()
    pred_da.values = pred_arr[0,0,:,:]
    
    # plot results compared to truth
    fig1 = matplotlib.pyplot.figure('sample prediction - temperature', figsize=(10,16))
    ax1 = fig1.add_subplot(2,1,1, title='sample truth: temp 850')
    select_ds._ds_norm['temperature'][2].sel(level=850).plot.contourf(ax=ax1)
    ax1 = fig1.add_subplot(2,1,2, title='sample prediction: temp 850')
    pred_da.plot.contourf(ax=ax1)
    fig1.savefig(out_dir / 'sample_temp_850.png')


def do_evaluation(ae_model, ds1):

    metrics = scores.continuous.rmse(
        ae_model.forward(ds1).detach().numpy(),
        ds1.numpy()
    )
    return metrics

def get_cmd_args():
    parser = argparse.ArgumentParser(
        prog='train_era5_autoencoder',
        description='Train an autoencoder on lowres era5 data',
    )
    
    parser.add_argument('--num-epochs', dest='num_epochs', type=int, default=10)
    parser.add_argument('--batch-size', dest='batch_size', type=int, default=4)
    parser.add_argument('--config-path', dest='config_path', type=pathlib.Path, default=pathlib.Path('config.json') )
    parser.add_argument('--learning-rate', dest='learning_rate', type=float, default=1e-4)
    parser.add_argument('--model-out-dir', dest='model_out_dir' , type=pathlib.Path, default=pathlib.Path('.'))
    parser.add_argument('--data-dir',dest='data_dir',type=pathlib.Path, default=None)
    parser.add_argument('--dev', dest='dev', action='store_true', help='train on a subset of 100 samples for faster debugging')
    parser.add_argument('--mlflow-url',dest='mlflow_url',type=str,default='')
    parser.add_argument('--mlflow-port',dest='mlflow_port', type=int,default=4455)
    parser.add_argument('--num-data-workers',dest='num_data_workers', type=int, default=4)

    cmd_args = parser.parse_args()
    return cmd_args


def main():
    cmd_args = get_cmd_args()
    tutorial_config = get_config(cmd_args.config_path)

    exp_name = 'era5_autoencoder'
    if cmd_args.mlflow_url == '':
       print('mlflow not being used')
       mlflow_server_uri = ''
       current_exp = None
    else:

        mlflow_server_uri, current_exp = setup_mlflow(cmd_args.mlflow_url, cmd_args.mlflow_port, exp_name)
    
    resolution_dict = {5.625: '5.625deg'}
    var_subset = ['temperature', 'geopotential']
    pl_subset = [500, 850]   

    print(f'training an autoencoder on the follow variables {var_subset}\n and the following pressure levels {pl_subset}')
    current_platform = tutorial_config['platform']
    root_data_dir = get_platform_dir(current_platform, tutorial_config)
    weatherbench_dir = root_data_dir / resolution_dict[5.625]
    
    if cmd_args.data_dir is not None:
        wb_arco_path = cmd_args.data_dir
    else:
        wb_arco_path = root_data_dir / 'wb_arco'

    train_interval = (
        datetime.datetime(2010,1,1,0,0),
        datetime.datetime(2012,1,1,0,0),
    )
    val_interval = (
        datetime.datetime(2013,1,1,0,0),
        datetime.datetime(2014,1,1,0,0),
    )
    
    (wb_train_ds, wb_train_loader, wb_val_ds, wb_val_loader) = create_data_loaders(wb_arco_path, 
                                                                                   var_subset,
                                                                                   pl_subset,
                                                                                   cmd_args.batch_size,
                                                                                   train_interval,
                                                                                   val_interval,
                                                                                   num_data_workers=cmd_args.num_data_workers,
                                                                                   dev=cmd_args.dev,
                                                                                  )
    print(f'using data at {wb_arco_path}')

    

    exp_dir = cmd_args.model_out_dir / exp_name 
    cdt = datetime.datetime.now()
    run_dir = exp_dir / f'run_{cdt.year:04d}{cdt.month:02d}{cdt.day:02d}_{cdt.hour:02d}{cdt.minute:02d}'
    try:
        run_dir.mkdir(parents=True)
        print(f'created run dir {run_dir}')
    except FileExistsError:
        print(f'run dir {run_dir} already exists')
    ae_model = run_training(train_ds=wb_train_ds,
                            train_loader=wb_train_loader,
                            val_ds=wb_val_ds,
                            val_loader=wb_val_loader,
                            num_epochs=cmd_args.num_epochs,
                            learning_rate=cmd_args.learning_rate,
                            num_channels=wb_train_ds.num_channels,
                            batch_size=cmd_args.batch_size,
                            current_exp=current_exp,
                            checkpoint_dir=run_dir,
                            optimizer=torch.optim.Adam,
                            )


    metrics_train = do_evaluation(ae_model, wb_train_ds[:10], )
    metrics_val = do_evaluation(ae_model, wb_val_ds[:10], )

    plot_sample_prediction(wb_val_ds, ae_model, run_dir)

    print('rmse train')
    print(metrics_train)
    
    print('rmse validation')
    print(metrics_val)


if __name__ == '__main__':
    main()


    
