import collections
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Tuple, Union

import brax
import brax.envs
import imageio
import jax
import mujoco as mj
import mujoco.mjx as mjx
import mujoco.viewer
import numpy
import numpy as np
import numpy.lib.npyio
import torch
from brax import envs
from brax.envs import _envs as _ENV_REGISTRY
from brax.training.acme.running_statistics import RunningStatisticsState
from brax.training.networks import MLP, ActivationFn, FeedForwardNetwork, Initializer
from jax import numpy as jp
from skrl.agents.torch import Agent
from skrl.envs.wrappers.torch import Wrapper

from utils.args import Args

StepData = collections.namedtuple(
    "StepData", ("observation", "logits", "action", "reward", "done", "truncation")
)


def is_memory_bank_valid(
    memory_bank: Union[np.lib.npyio.NpzFile, str, Path],
    expected_keys: list = ["states", "actions", "next_states", "rewards", "dones"],
    expected_array_dims: list = [2, 2, 2, 1, 1],
) -> bool:
    """
    Validate the structure of a reinforcement learning memory bank.

    Args:
        memory_bank: Either an NpzFile object or path to .npz file containing the memory bank
        expected_keys: List of expected keys in the memory bank
        expected_array_dims: List of expected array dimensions for each key

    Returns:
        bool: True if memory bank is valid

    Raises:
        ValueError: If memory bank is invalid with detailed error message
    """
    # Load the data if path is provided
    if isinstance(memory_bank, (str, Path)):
        memory_bank = np.load(memory_bank, allow_pickle=True)

    memory_bank_keys = list(memory_bank.keys())

    # Check if all expected keys are present
    missing_keys = [key for key in expected_keys if key not in memory_bank_keys]
    if missing_keys:
        raise ValueError(
            f"Memory bank is missing required keys: {missing_keys}. "
            f"Found keys: {memory_bank_keys}"
        )

    # Check array dimensions for each key
    for key, expected_dim in zip(expected_keys, expected_array_dims):
        actual_dim = len(memory_bank[key].shape)
        if actual_dim != expected_dim:
            raise ValueError(
                f"Key '{key}' has wrong dimensions. "
                f"Expected {expected_dim}D array, got {actual_dim}D array. "
                f"Shape: {memory_bank[key].shape}"
            )

    # Check that all arrays have consistent lengths (first dimension)
    lengths = {key: memory_bank[key].shape[0] for key in expected_keys}
    if len(set(lengths.values())) > 1:
        raise ValueError(
            f"Arrays have inconsistent lengths: {lengths}. "
            "All arrays must have the same length in the first dimension."
        )

    return True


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

    checkpoint_dir = session_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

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


def get_mlp_architecture_from_params(
    params: Union[Tuple[RunningStatisticsState, Dict], str, Path],
) -> List[int]:
    if isinstance(params, str):
        params = Path(params)
    if isinstance(params, Path):
        params = model.load_params(params)

    parameter_dict: dict = params[1]["params"]
    hidden_keys: List[str] = list(parameter_dict.keys())
    dims = []
    for i, hk in enumerate(hidden_keys):
        layer_shape = np.array(parameter_dict[hk]["kernel"]).shape
        if i == len(hidden_keys) - 1:
            dims.append(layer_shape[1])
        else:
            dims.append(layer_shape[0])
    dims[-1] //= 2
    return dims


def generate_demo_video(
    env_name: str,
    policy: FeedForwardNetwork,
    n_steps: int = 500,
    render_every: int = 2,
    camera_name: str = "side",
) -> list[np.ndarray]:
    """
    Generates a demonstration video of a reinforcement learning agent's performance.

    This function creates a video by simulating an environment and rendering frames
    at specified intervals. The agent's actions are determined using a provided
    inference function and trained model parameters.

    Args:
        env_name (str): Name of the Brax environment to simulate.
        policy (FeedForwardNetwork): Policy network for the agent.
        n_steps (int): Number of simulation steps to run. Defaults to 500.
        render_every (int): Frequency of rendering frames (every `render_every` steps).
                            Defaults to 2.
        camera_name (str): Name of the camera to use for rendering. Defaults to "side".

    Returns:
        list[np.ndarray]: A list of rendered video frames, where each frame is a NumPy
                          array representing the image in RGB format.

    Raises:
        ValueError: If the environment is not registered, no cameras are available,
                   or the specified camera is not found.
    """
    # Check if environment is registered
    if env_name not in _ENV_REGISTRY:
        raise ValueError(
            f"Environment '{env_name}' is not registered. Available environments: {list(_ENV_REGISTRY.keys())}"
        )

    # Initialize environment
    eval_env = envs.get_environment(env_name)

    # Check if environment uses MuJoCo backend
    if not hasattr(eval_env.sys, "mj_model"):
        raise ValueError(
            f"Environment '{env_name}' does not use MuJoCo backend. Video generation only works with MuJoCo environments."
        )

    # Get MuJoCo model and data
    mj_model: mj.MjModel = eval_env.sys.mj_model
    print(mj_model)
    mj_data = mj.MjData(mj_model)

    # Initialize renderer and check cameras
    renderer = mj.Renderer(mj_model)

    # Get available cameras
    available_cameras = []
    for i in range(mj_model.ncam):
        cam_name = (
            mj_model.names[mj_model.name_camadr[i] :].decode("utf-8").split("\x00")[0]
        )
        if cam_name:
            available_cameras.append(cam_name)

    # Check if any cameras exist
    if not available_cameras:
        raise ValueError("No cameras found in the MuJoCo model. Cannot render frames.")

    # Check if requested camera exists
    if camera_name not in available_cameras:
        raise ValueError(
            f"Camera '{camera_name}' not found. Available cameras: {available_cameras}"
        )

    # JIT compile functions for performance
    jit_policy = jax.jit(policy)
    jit_step = jax.jit(eval_env.step)
    rng = jax.random.PRNGKey(0)

    frames = []
    for i in range(n_steps):
        act_rng, rng = jax.random.split(rng)

        # Get observation and action
        obs = eval_env._get_obs(mjx.put_data(mj_model, mj_data), ctrl)
        ctrl, _ = jit_policy(obs, act_rng)
        mj_data.ctrl = ctrl

        # Physics step
        mj.mj_step(mj_model, mj_data)

        # Render frame at specified interval
        if i % render_every == 0:
            try:
                renderer.update_scene(mj_data, camera=camera_name)
                frame = renderer.render()
                if frame is not None:  # Check if rendering was successful
                    frames.append(frame)
            except Exception as e:
                warnings.warn(f"Failed to render frame at step {i}: {str(e)}")

    if not frames:
        raise RuntimeError("No frames were successfully rendered.")

    # Transpose frames to (time, channels, height, width)
    frames = np.transpose(np.array(frames), axes=(0, 3, 1, 2))
    return frames


# def generate_demo_video(
#     env_name: str,
#     make_inference_fn: Callable,
#     params: tuple,
#     n_steps: int = 500,
#     render_every: int = 2,
#     camera_name: str = "side",
# ) -> list[np.ndarray]:
#     """
#     Generates a demonstration video of a reinforcement learning agent's performance.

#     This function creates a video by simulating an environment and rendering frames
#     at specified intervals. The agent's actions are determined using a provided
#     inference function and trained model parameters.

#     Args:
#         args (Args): Command-line arguments or configuration for the environment.
#         make_inference_fn (Callable): A function that generates an inference function
#                                        from model parameters.
#         params (tuple): Placeholder for model parameters (unused; parameters are loaded
#                         from the session path).
#         n_steps (int): Number of simulation steps to run. Defaults to 500.
#         render_every (int): Frequency of rendering frames (every `render_every` steps).
#                             Defaults to 2.

#     Returns:
#         list[np.ndarray]: A list of rendered video frames, where each frame is a NumPy
#                           array representing the image in RGB format.
#     """
#     inference_fn = make_inference_fn(params)
#     jit_inference_fn = jax.jit(inference_fn)

#     eval_env = envs.get_environment(env_name)
#     jit_reset = jax.jit(eval_env.reset)
#     jit_step = jax.jit(eval_env.step)
#     rng = jax.random.PRNGKey(0)
#     mj_model = eval_env.sys.mj_model
#     mj_data = mj.MjData(mj_model)

#     renderer = mj.Renderer(mj_model)
#     ctrl = jp.zeros(mj_model.nu)

#     frames = []
#     for i in range(n_steps):
#         act_rng, rng = jax.random.split(rng)

#         obs = eval_env._get_obs(mjx.put_data(mj_model, mj_data), ctrl)
#         ctrl, _ = jit_inference_fn(obs, act_rng)

#         mj_data.ctrl = ctrl
#         # for _ in range(eval_env._n_frames):

#         mj.mj_step(mj_model, mj_data)  # Physics step using MuJoCo mj_step.

#         if i % render_every == 0:
#             renderer.update_scene(mj_data, camera=camera_name)
#             frames.append(renderer.render())

#     frames = np.transpose(np.array(frames), axes=(0, 3, 1, 2))
#     return frames


def generate_demo_video_skrl(
    env: brax.envs.Env,
    agent: Agent,
    device: str = "cpu",
    n_steps: int = 500,
    render_every: int = 2,
) -> np.ndarray:
    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    # initialize the state
    rng = jax.random.PRNGKey(0)
    state: brax.State = jit_reset(rng)
    rollout = [state.pipeline_state]

    for i in range(n_steps):
        ctrl, _, _ = agent.act(
            # ctrl, _ = agent.act(
            states=torch.tensor(state.obs.tolist(), device="cpu"),
            timestep=i,
            timesteps=n_steps,
        )
        # ctrl.numpy()
        state = jit_step(state, ctrl.detach().numpy())
        rollout.append(state.pipeline_state)

    # convert to numpy array
    frames = np.array(env.render(rollout[::render_every]))
    # frames = np.array(eval_env.render(rollout[::render_every]))

    # proper dimensions of frames
    frames = np.transpose(np.array(frames), axes=(0, 3, 1, 2))

    return frames


def save_frames_as_video(
    frames: np.ndarray,
    output_path: Union[str, Path],
    fps: int = 30,
    quality: int = 8,
    format: str = "mp4",
) -> None:
    """
    Save frames as a video file.

    Args:
        frames: numpy array of shape (n_frames, channels, height, width)
        output_path: path to save the video
        fps: frames per second
        quality: video quality (1-10, higher is better)
        format: video format ('mp4', 'gif', 'avi', etc.)
    """
    # Convert frames from (n_frames, channels, height, width) to (n_frames, height, width, channels)
    video_frames = np.transpose(frames, (0, 2, 3, 1))

    # Convert to uint8 if needed
    if video_frames.dtype != np.uint8:
        if video_frames.max() <= 1.0:
            video_frames = (video_frames * 255).astype(np.uint8)
        else:
            video_frames = video_frames.astype(np.uint8)

    # Create parent directories if they don't exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Save the video
    writer = imageio.get_writer(output_path, fps=fps, quality=quality, format=format)
    for frame in video_frames:
        writer.append_data(frame)
    writer.close()
