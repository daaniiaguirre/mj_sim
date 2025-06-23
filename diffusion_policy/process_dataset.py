import ast  # For safely evaluating string representations of lists
import csv
import json
import os
import pickle

# import albumentations as A
from typing import Any, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from diffusion_policy.config_manager import get_config, train_transform
from diffusion_policy.state_representation_utils import action2T, q2action

config = get_config()


def read_data_from_csv(csv_file: str) -> List[List[np.ndarray]]:
    """Read data from a CSV file and return as a list of numpy arrays.

    Args:
        csv_file: Path to the CSV file with headers: image_filename, step, current_state, action, action_dt

    Returns:
        List of lists containing [image_filename, current_state_array, action_array]
    """
    data = []
    with open(csv_file, "r") as file:
        csv_reader = csv.reader(file)
        next(csv_reader)  # Skip header row

        for row in csv_reader:
            print("row: ", row)
            # if len(row) < 5:  # Ensure we have all required columns
            #     continue

            # Extract data from CSV row
            image_filename, _, current_state_str, action_str, action_dt_str = row

            # Convert string representations to actual lists
            try:
                current_state_list = ast.literal_eval(current_state_str)
                action_list = ast.literal_eval(action_str)
                action_dt_list = ast.literal_eval(action_dt_str)
            except (ValueError, SyntaxError):
                print(f"Error parsing arrays in row: {row}")
                continue

            # Convert to numpy arrays
            state_array = np.array(current_state_list, dtype=np.float32)
            action_array = np.array(action_list, dtype=np.float32)
            action_dt_array = np.array(action_dt_list, dtype=np.float32)

            print("image_filename: ", image_filename)
            print("state_array: ", state_array)
            print("action_array: ", action_array)
            print("action_dt_array: ", action_dt_array)

            data.append([image_filename, state_array, action_array])

    return data


def load_data_files(folder_path):
    print(f"folder_path: {folder_path}")
    data = []
    episode_indices = []
    end_pointer = 0
    folders = os.listdir(folder_path)
    for folder in folders:
        print(f"{folder_path}/{folder}/recordings_test.csv")
        curr_data = read_data_from_csv(f"{folder_path}/{folder}/recordings_test.csv")
        print("curr_data: ", curr_data)
        num_data = len(curr_data)
        end_pointer += num_data
        for elem in curr_data:  # TODO: Find a better way to do this...
            data.append(elem)
        episode_indices.append(end_pointer)
    return data, np.array(episode_indices)


def create_sample_indices(
    episode_ends: np.ndarray,
    sequence_length: int,
    pad_before: int = 0,
    pad_after: int = 0,
):
    indices = list()
    for i in range(len(episode_ends)):
        start_idx = 0
        if i > 0:
            start_idx = episode_ends[i - 1]
        end_idx = episode_ends[i]
        episode_length = end_idx - start_idx

        min_start = -pad_before
        max_start = episode_length - sequence_length + pad_after

        # range stops one idx before end
        for idx in range(min_start, max_start + 1):
            buffer_start_idx = max(idx, 0) + start_idx
            buffer_end_idx = min(idx + sequence_length, episode_length) + start_idx
            start_offset = buffer_start_idx - (idx + start_idx)
            end_offset = (idx + sequence_length + start_idx) - buffer_end_idx
            sample_start_idx = 0 + start_offset
            sample_end_idx = sequence_length - end_offset
            indices.append(
                [buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx]
            )
    indices = np.array(indices)
    return indices


def sample_sequence(
    train_data,
    sequence_length,
    buffer_start_idx,
    buffer_end_idx,
    sample_start_idx,
    sample_end_idx,
):
    result = dict()
    for key, input_arr in train_data.items():
        sample = input_arr[buffer_start_idx:buffer_end_idx]
        data = sample
        if (sample_start_idx > 0) or (sample_end_idx < sequence_length):
            data = np.zeros(
                shape=(sequence_length,) + input_arr.shape[1:], dtype=input_arr.dtype
            )
            if sample_start_idx > 0:
                data[:sample_start_idx] = sample[0]
            if sample_end_idx < sequence_length:
                data[sample_end_idx:] = sample[-1]
            data[sample_start_idx:sample_end_idx] = sample
        result[key] = data
    return result


def get_data_stats(data):
    print("[DEBUG] data: ", data)
    # TODO: Hacky way of dealing with zero difference in stats
    data = data.reshape(-1, data.shape[-1])
    stats = {
        #'min': np.min(data, axis=0), #-0.001,
        # "min": np.min(data - 0.00000001, axis=0),  # -0.001,
        "min": np.min(data - 0.0001, axis=0),  # -0.001,
        #'max': np.max(data, axis=0)  #+0.001
        # "max": np.max(data + 0.00000001, axis=0),  # +0.001
        "max": np.max(data + 0.0001, axis=0),  # +0.001
    }
    return stats


# def get_data_stats(data: np.ndarray, epsilon: float = 1e-8) -> dict[str, np.ndarray]:
#     """Calculate min/max statistics for data with protection against zero differences.

#     Args:
#         data: Input array of shape (..., features)
#         epsilon: Small value to add when min==max to prevent zero differences

#     Returns:
#         Dictionary with 'min' and 'max' arrays
#     """
#     data_2d = data.reshape(-1, data.shape[-1])  # Flatten all but last dimension
#     data_min = np.min(data_2d, axis=0)
#     data_max = np.max(data_2d, axis=0)

#     # Handle cases where min == max by expanding the range slightly
#     needs_adjustment = np.isclose(data_min, data_max, atol=1e-12)
#     data_min = np.where(needs_adjustment, data_min - epsilon, data_min)
#     data_max = np.where(needs_adjustment, data_max + epsilon, data_max)

#     return {
#         'min': data_min,
#         'max': data_max
#     }


def normalize_data(data, stats):
    # nomalize to [0,1]
    ndata = (data - stats["min"]) / (stats["max"] - stats["min"])
    # normalize to [-1, 1]
    ndata = ndata * 2 - 1
    return ndata


def unnormalize_data(ndata, stats):
    ndata = (ndata + 1) / 2
    data = ndata * (stats["max"] - stats["min"]) + stats["min"]
    return data


class ImageDataset(Dataset):
    def __init__(
        self,
        dataset_path: str,
        pred_horizon: int,
        obs_horizon: int,
        action_horizon: int,
        eval_mode: bool = False,
    ):
        # TODO: Load in dataset root
        print("dataset_path: ", dataset_path)
        self.data, self.episode_indices = load_data_files(dataset_path)
        print("self.data: ", self.data)

        # Get images
        if not config["only_states"]:
            train_image_data = []
            for data in self.data:
                # print("Data: ", data[0])
                observation_image = self.load_image(data[0])  # Load the left image
                train_image_data.append(observation_image)

            # shapes = [np.shape(x) for x in train_image_data]
            # print(shapes)
            train_image_data = [
                img.numpy() for img in train_image_data
            ]  # Convert tensors to NumPy arrays
            train_image_data = np.array(train_image_data)  # Now it should work

        def to_norm_data(num):
            to_norm_data = []
            for row in self.data:
                to_norm_data.append(row[num])
            to_norm_data = np.array(to_norm_data)
            return to_norm_data  # self.get_data_stats(to_norm_data)

        train_data = {
            # first two dims of state vector are agent (i.e. gripper) locations
            "agent_pos": to_norm_data(1),
            "action": to_norm_data(2),
        }

        episode_ends = self.episode_indices

        print(
            "[DEBUG]: train_data (agent_pos): ",
            train_data["agent_pos"].shape,
            train_data["agent_pos"].dtype,
        )
        print(
            "[DEBUG]: train_data (action): ",
            train_data["action"].shape,
            train_data["action"].dtype,
        )
        print(
            "[DEBUG]: dataset_root (episode_ends): ",
            episode_ends.shape,
            episode_ends.dtype,
            " -> ",
            episode_ends,
        )

        # compute start and end of each state-action sequence
        # also handles padding
        indices = create_sample_indices(
            episode_ends=episode_ends,
            sequence_length=pred_horizon,
            pad_before=obs_horizon - 1,
            pad_after=action_horizon - 1,
        )

        # compute statistics and normalized data to [-1,1]
        stats = dict()
        normalized_train_data = dict()
        for key, data in train_data.items():
            print("[DEBUG] key: ", key)
            stats[key] = get_data_stats(data)
            normalized_train_data[key] = normalize_data(data, stats[key])

        # images are already normalized
        if not config["only_states"]:
            normalized_train_data["image"] = train_image_data

        self.indices = indices
        self.stats = stats
        self.normalized_train_data = normalized_train_data
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.obs_horizon = obs_horizon
        self.nsamples = []

        # Save the stats to pickle
        # Can be loaded during eval, no need to recompute
        with open("stats.pkl", "wb") as f:
            print("[INFO] stats:\n", stats)
            pickle.dump(stats, f)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # get the start/end indices for this datapoint
        buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx = (
            self.indices[idx]
        )

        # get nomralized data using these indices
        nsample = sample_sequence(
            train_data=self.normalized_train_data,
            sequence_length=self.pred_horizon,
            buffer_start_idx=buffer_start_idx,
            buffer_end_idx=buffer_end_idx,
            sample_start_idx=sample_start_idx,
            sample_end_idx=sample_end_idx,
        )

        if not config["only_states"]:
            nsample["image"] = nsample["image"][: self.obs_horizon, :]
        nsample["agent_pos"] = nsample["agent_pos"][: self.obs_horizon, :]
        return nsample

    def load_image(self, image_path):
        image = Image.open(image_path)
        # Apply the transformation pipeline to the image
        # Convert the image to RGB (removes the alpha channel if present)
        image = image.convert("RGB")
        image = train_transform(image)
        return image


if __name__ == "__main__":
    # read_data_from_csv(csv_file="../recordings/recordings_0/recordings.csv")
    # dataset_path = "data/train"
    # pred_horizon = 16
    # obs_horizon = 4
    # action_horizon = 8
    # dataset = ImageDataset(dataset_path, pred_horizon, obs_horizon, action_horizon)

    # img = dataset.load_image(image_path="data/train/recording-traj-03-19-2025-09-58-49/images/left_image_0_03-19-2025-09-58-49.png")
    # img.show()

    from config_manager import dummy_transform

    image_path = "data/train/recording-traj-03-19-2025-10-12-15/images/left_image_0_03-19-2025-10-12-15.png"
    image = Image.open(image_path)
    image = image.convert("RGB")
    image = dummy_transform(image)
    image.show()
