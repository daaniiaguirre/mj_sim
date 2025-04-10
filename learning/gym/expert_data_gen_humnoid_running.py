from pathlib import Path

import jax
import numpy as np
from brax import envs
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from jax import numpy as jp

from learning.envs.humanoid_running import HumanoidRunning
from utils.learning import get_dimensions_from_params

# Initialize environment and agent
_LEARNING = Path(__file__).parent.parent
_MODEL = _LEARNING / "docs" / "humanoid_running"
params = model.load_params(_MODEL)

# Get observation and action dimensions
o_dim, a_dim = get_dimensions_from_params(params)

# Create PPO networks
ppo_network = ppo_networks.make_ppo_networks(
    observation_size=o_dim,
    action_size=a_dim,
    preprocess_observations_fn=running_statistics.normalize,
)
make_inference_fn = ppo_networks.make_inference_fn(ppo_network)
inference_fn = jax.jit(make_inference_fn(params))

# Setup environment
envs.register_environment("humanoid", HumanoidRunning)
eval_env = envs.get_environment("humanoid")

# JIT compiled functions
jit_reset = jax.jit(eval_env.reset)
jit_step = jax.jit(eval_env.step)

# Simulation parameters
n_episodes = 10  # Number of episodes to collect
max_episode_length = 1000  # Maximum steps per episode
seed = 42

# Initialize RNG
rng = jax.random.PRNGKey(seed)

# Data collection lists (we'll convert to arrays later)
all_states = []
all_actions = []
all_next_states = []
all_rewards = []
all_dones = []
all_episode_lengths = []
all_metrics = []

for episode in range(n_episodes):
    # Reset environment
    rng, reset_rng = jax.random.split(rng)
    state = jit_reset(reset_rng)

    episode_data = {
        "states": [],
        "actions": [],
        "next_states": [],
        "rewards": [],
        "dones": [],
        "metrics": [],
    }

    for t in range(max_episode_length):
        # Get action from policy
        rng, act_rng = jax.random.split(rng)
        ctrl, _ = inference_fn(state.obs, act_rng)

        # Step environment
        next_state = jit_step(state, ctrl)

        # Store transition
        episode_data["states"].append(state.obs)
        episode_data["actions"].append(ctrl)
        episode_data["next_states"].append(next_state.obs)
        episode_data["rewards"].append(next_state.reward)
        episode_data["dones"].append(next_state.done)
        episode_data["metrics"].append(next_state.metrics)

        # Update state
        state = next_state

        # Check if episode terminated
        if state.done:
            break

    # Store episode data
    ep_length = len(episode_data["states"])
    all_episode_lengths.append(ep_length)

    all_states.extend(episode_data["states"])
    all_actions.extend(episode_data["actions"])
    all_next_states.extend(episode_data["next_states"])
    all_rewards.extend(episode_data["rewards"])
    all_dones.extend(episode_data["dones"])
    all_metrics.extend(episode_data["metrics"])

    print(
        f"Episode {episode + 1}/{n_episodes} - Length: {ep_length} - Reward: {np.sum(episode_data['rewards']):.2f}"
    )

# Convert to numpy arrays
dataset = {
    "states": np.array(all_states),
    "actions": np.array(all_actions),
    "next_states": np.array(all_next_states),
    "rewards": np.array(all_rewards),
    "dones": np.array(all_dones),
    "episode_lengths": np.array(all_episode_lengths),
    "timesteps": np.arange(len(all_states)),
}

# Add metrics (each metric becomes its own array)
metric_names = all_metrics[0].keys() if all_metrics else []
for name in metric_names:
    dataset[name] = np.array([m[name] for m in all_metrics])

# Save dataset
output_path = "tmp/humanoid_running_single_sim_dataset.npz"
np.savez(output_path, **dataset)
print(f"Dataset saved to {output_path}")
print(f"Collected {len(all_states)} transitions across {n_episodes} episodes")
