import json
import time
from pathlib import Path
from typing import Dict, List

import jax
import mujoco as mj
import numpy as np
import torch
from brax import envs
from skrl.envs.torch import wrap_env
from skrl.models.torch import DeterministicMixin, Model

from learning.algos.pytorch.bc import BC, BC_DEFAULT_CONFIG, BCmodel
from learning.envs.humanoid_running import HumanoidRunning

_LEARNING = Path(__file__).parent.parent
_MODEL_PATH = "runs/25-03-30_22-44-32-787620_BC/checkpoints/best_agent.pt"
_OUTPUT_PATH = _LEARNING / "simulation_logs.json"

# Initialize device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Register environment
# Register environment
envs.register_environment("humanoid", HumanoidRunning)
# env = envs.get_environment("humanoid")
env = envs.create(
    "humanoid",
    # batch_size=2,
    # batch_size=args.num_envs,
    # episode_length=args.episode_length,
    backend="mjx",
)
# env = wrap_env(env)

# Get Mujoco model
mj_model: mj.MjModel = env.sys.mj_model
mj_data = mj.MjData(mj_model)

# Initialize logging dictionary
simulation_log: Dict[str, List] = {
    "timesteps": [],
    "qpos": [],
    "qvel": [],
    "cinert": [],
    "cvel": [],
    "qfrc_actuator": [],
    "observations": [],
    "next_observations": [],
    "rewards": [],
    "actions": [],
    "controls": [],
    "time": [],
}


def get_obs(data: mj.MjData) -> np.ndarray:
    """Observes humanoid body position, velocities, and angles."""
    position = data.qpos.copy()
    position = position[2:]  # Remove first two elements

    # Convert Mujoco data to numpy array
    obs = np.concatenate(
        [
            position,
            data.qvel,
            data.cinert[1:].ravel(),
            data.cvel[1:].ravel(),
            data.qfrc_actuator,
        ]
    )
    return obs.astype(np.float32)


def get_reward(data: mj.MjData) -> float:
    forward_reward_weight = 1.25
    ctrl_cost_weight = 0.1
    healthy_reward = 5.0
    terminate_when_unhealthy = True
    healthy_z_range = (1.0, 2.0)
    reset_noise_scale = 1e-2
    exclude_current_positions_from_observation = True

    com_before = data.subtree_com[1]
    com_after = data.subtree_com[1]
    velocity = (com_after - com_before) / mj_model.opt.timestep
    forward_reward = forward_reward_weight * velocity[0]

    min_z, max_z = healthy_z_range
    is_healthy = np.where(data.qpos[2] < min_z, 0.0, 1.0)
    is_healthy = np.where(data.qpos[2] > max_z, 0.0, is_healthy)
    if terminate_when_unhealthy:
        healthy_reward = healthy_reward
    else:
        healthy_reward = healthy_reward * is_healthy

    ctrl_cost = ctrl_cost_weight * np.sum(np.square(action))

    reward = forward_reward + healthy_reward - ctrl_cost

    return reward


def load_bc_model(model_path: Path, device: torch.device) -> BC:
    """Load a trained BC model"""

    models = {
        "policy": BCmodel(
            observation_space=env.observation_size,
            # observation_space=env.observation_space.shape[0],
            action_space=env.action_size,
            # action_space=env.action_space.shape[0],
            device=device,
        )
    }

    agent = BC(
        models=models,
        observation_space=env.observation_size,
        # observation_space=env.observation_space.shape,
        action_space=env.action_size,
        # action_space=env.action_space.shape,
        device=device,
        cfg=BC_DEFAULT_CONFIG,
    )

    models["policy"].eval()

    agent.load(model_path)
    # agent.eval()
    return agent


# Load the BC policy
model = load_bc_model(_MODEL_PATH, device)

# Simulation parameters
num_steps = 1000  # Adjust as needed
start_time = time.time()

for step in range(num_steps):
    step_start = time.time()

    # Log state data
    simulation_log["timesteps"].append(step)
    simulation_log["qpos"].append(mj_data.qpos.copy().tolist())
    simulation_log["qvel"].append(mj_data.qvel.copy().tolist())
    simulation_log["cinert"].append(mj_data.cinert[1:].ravel().copy().tolist())
    simulation_log["cvel"].append(mj_data.cvel[1:].ravel().copy().tolist())
    simulation_log["qfrc_actuator"].append(mj_data.qfrc_actuator.copy().tolist())
    simulation_log["time"].append(time.time() - start_time)

    # Get observation
    obs = get_obs(mj_data)
    simulation_log["observations"].append(obs.tolist())

    # Convert to PyTorch tensor and add batch dimension
    obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)

    # Get action from policy
    with torch.no_grad():
        actions, _, _ = model.policy({"states": obs_tensor})
        # actions, _, _ = model["policy"]({"states": obs_tensor})
        # actions, _, _ = model["policy"].act({"states": obs_tensor})
        # actions, _, _ = policy.act({"states": obs_tensor}, role="policy")

    # Convert action to numpy and remove batch dimension
    action = actions.squeeze(0).cpu().numpy()
    simulation_log["actions"].append(action.tolist())

    # Apply control
    mj_data.ctrl = action
    simulation_log["controls"].append(mj_data.ctrl.copy().tolist())

    simulation_log["rewards"].append(get_reward(mj_data))
    # Step simulation
    mj.mj_step(mj_model, mj_data)

    simulation_log["next_observations"].append(get_obs(mj_data).tolist())

    # Rudimentary time keeping
    time_until_next_step = mj_model.opt.timestep - (time.time() - step_start)
    if time_until_next_step > 0:
        time.sleep(time_until_next_step)

# Save simulation data to JSON
with open(_OUTPUT_PATH, "w") as f:
    json.dump(simulation_log, f, indent=2)

print(f"Simulation data saved to {_OUTPUT_PATH}")
