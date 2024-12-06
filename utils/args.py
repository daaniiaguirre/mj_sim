from abc import ABC
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from brax.training.acme.running_statistics import RunningStatisticsState
from brax.training.agents.ppo import train as ppo


@dataclass(frozen=True)
class Args(ABC):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str
    """Name of the environment to train on."""

    algo: Callable = ppo.train
    """Algorithm to use for training (e.g., 'ppo.train', 'sac.train')."""

    num_timesteps: int = 20_000_000
    """Total number of timesteps to train the agent."""

    num_evals: int = 5
    """Number of evaluations to perform during training."""

    episode_length: int = 1000
    """Maximum length of an episode in steps."""

    normalize_observations: bool = True
    """Whether to normalize observations during training."""

    action_repeat: int = 1
    """Number of times each action is repeated."""

    unroll_length: int = 10
    """Length of unrolled sequences during training."""

    num_minibatches: int = 24
    """Number of minibatches for policy updates."""

    num_updates_per_batch: int = 8
    """Number of updates per batch of data."""

    discounting: float = 0.97
    """Discount factor for future rewards."""

    learning_rate: float = 3e-4
    """Learning rate for the optimizer."""

    entropy_cost: float = 1e-3
    """Coefficient for the entropy regularization term."""

    num_envs: int = 3072
    """Number of parallel environments to run during training."""

    batch_size: int = 512
    """Batch size used during training."""

    seed: int = 0
    """Random seed for reproducibility."""


def create_data_directory(environment_name: str, session_name: str) -> Path:
    """
    Create a directory structure for storing data related to a specific environment and session.

    Args:
        environment_name (str): The name of the environment.
        session_name (str): The name of the session.

    Returns:
        Path: The path to the created session directory.
    """
    root_dir = Path(__file__).parent.parent
    data_dir = root_dir / "learning" / "data"
    session_dir = data_dir / environment_name / session_name
    session_dir.mkdir(parents=True, exist_ok=True)
    print(f"Created directories for session: {session_dir}")
    return session_dir


def get_dimensions_from_params(
    params: Tuple[RunningStatisticsState, Dict],
) -> Tuple[int, int]:
    """
    Extract observation and action dimensions from model parameters.

    Args:
        params (Tuple[RunningStatisticsState, dict]):
            A tuple containing the running statistics state and a dictionary of model parameters.

    Returns:
        Tuple[int, int]: A tuple where the first element is the observation dimension (o_dim)
                         and the second element is the action dimension (a_dim).
    """
    parameter_dict = params[1]["params"]
    hidden_keys: List[str] = list(parameter_dict.keys())
    hidden_first, hidden_last = hidden_keys[0], hidden_keys[-1]

    # Observation dimension
    o_dim = np.array(parameter_dict[hidden_first]["kernel"]).shape[0]

    # Action dimension (last layer output divided by 2)
    a_dim = np.array(parameter_dict[hidden_last]["kernel"]).shape[1] // 2

    return o_dim, a_dim
