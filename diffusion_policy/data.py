import os

import torch

from diffusion_policy.process_dataset import ImageDataset


def load_data(config):
    # TODO: Do eval split

    # TODO: Is there a better way of doing this?
    dataset_path = config["dataset_path"]
    pred_horizon = config["pred_horizon"]
    obs_horizon = config["obs_horizon"]
    action_horizon = config["action_horizon"]

    # Create an instance of your custom dataset
    train_dataset = ImageDataset(
        os.path.join(dataset_path, "train"), pred_horizon, obs_horizon, action_horizon
    )
    val_dataset = ImageDataset(
        os.path.join(dataset_path, "val"), pred_horizon, obs_horizon, action_horizon
    )

    # Create a data loader
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        num_workers=20,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
    )

    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        num_workers=20,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
    )

    return train_dataloader, val_dataloader, train_dataset, val_dataset
