"""Checkpointing for TD3."""

import json
from typing import Any, Union

from brax.training import types
from brax.training.agents.ppo import networks as ppo_networks
from etils import epath
from ml_collections import config_dict

from learning.utils import checkpoint

_CONFIG_FNAME = "ppo_network_config.json"


def save(
    path: Union[str, epath.Path],
    step: int,
    params: Any,
    config: config_dict.ConfigDict,
):
    """Saves a checkpoint."""
    return checkpoint.save(path, step, params, config, _CONFIG_FNAME)


def load(
    path: Union[str, epath.Path],
):
    """Loads checkpoint."""
    return checkpoint.load(path)


def network_config(
    observation_size: types.ObservationSize,
    action_size: int,
    normalize_observations: bool,
    network_factory: types.NetworkFactory[Union[ppo_networks.PPONetworks]],
) -> config_dict.ConfigDict:
    """Returns a config dict for re-creating a network from a checkpoint."""
    return checkpoint.network_config(
        observation_size, action_size, normalize_observations, network_factory
    )


def _get_ppo_network(
    config: config_dict.ConfigDict,
    network_factory: types.NetworkFactory[ppo_networks.PPONetworks],
) -> ppo_networks.PPONetworks:
    """Generates a PPO network given config."""
    return checkpoint.get_network(
        config, network_factory
    )  # pytype: disable=bad-return-type


def load_policy(
    path: Union[str, epath.Path],
    network_factory: types.NetworkFactory[
        ppo_networks.PPONetworks
    ] = ppo_networks.make_ppo_networks,
    deterministic: bool = True,
):
    """Loads policy inference function from PPO checkpoint."""
    path = epath.Path(path)

    config_path = path.parent / _CONFIG_FNAME
    if not config_path.exists():
        raise ValueError(f"PPO config file not found at {config_path.as_posix()}")

    config = config_dict.create(**json.loads(config_path.read_text()))

    params = load(path)
    ppo_network = _get_ppo_network(config, network_factory)
    make_inference_fn = ppo_networks.make_inference_fn(ppo_network)

    return make_inference_fn(params, deterministic=deterministic)
