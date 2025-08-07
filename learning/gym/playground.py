import collections
import os
import time
from collections import defaultdict
from pathlib import Path

import brax.envs as envs
import jax
import jax.numpy as jp
import matplotlib.pyplot as plt
import numpy as np
import torch
from mujoco_playground import registry, wrapper
from mujoco_playground._src.dm_control_suite.cartpole import Balance

from learning.algos.pytorch.td3 import TD3
from utils.cfg import TD3Cfg
from utils.learning import train

StepData = collections.namedtuple(
    "StepData", ("observation", "logits", "action", "reward", "done", "truncation")
)

# Initialize storage for metrics
metrics_history = defaultdict(list)


def progress_cb(total_steps, progress_metrics):
    # Store metrics for plotting
    for key, value in progress_metrics.items():
        metrics_history[key].append((total_steps, value))

    # Print progress
    print(
        f"Step {total_steps}: Reward={progress_metrics.get('eval/episode_reward', 'N/A'):.2f}"
    )

    # Plot and save the reward curve
    plot_reward_curve(metrics_history, save_path="training_progress.png")


def plot_reward_curve(metrics_history, save_path="training_progress.png"):
    plt.figure(figsize=(10, 6))

    # Extract reward data if available
    if "eval/episode_reward" in metrics_history:
        steps, rewards = zip(*metrics_history["eval/episode_reward"])
        plt.plot(steps, rewards, label="Episode Reward", color="blue")

    # Add other metrics if you want to plot them
    if "speed/steps_per_sec" in metrics_history:
        steps, speeds = zip(*metrics_history["speed/steps_per_sec"])
        plt.plot(steps, speeds, label="Steps/sec", color="green", alpha=0.5)

    plt.xlabel("Training Steps")
    plt.ylabel("Reward / Speed")
    plt.title("Training Progress")
    plt.legend()
    plt.grid(True)

    # Create directory if it doesn't exist
    _MJ_SIM = Path(__file__).parent.parent.parent
    save_path = Path(_MJ_SIM / save_path)
    # save_path.parent.mkdir(exist_ok=True,parents=True)
    # os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save the figure
    plt.savefig(save_path)
    plt.close()

    print(f"Saved training progress plot to {save_path}")


def _jax_to_torch(tensor):
    import torch.utils.dlpack as tpack  # pytype: disable=import-error # pylint: disable=import-outside-toplevel

    tensor = tpack.from_dlpack(tensor)
    return tensor


def _torch_to_jax(tensor):
    from jax.dlpack import from_dlpack  # pylint: disable=import-outside-toplevel

    tensor = from_dlpack(tensor)
    return tensor


env_name = "inverted_pendulum"
# env_name = "CartpoleBalance"

# pg_env = registry.load(env_name)

# env = wrapper.wrap_for_brax_training(pg_env)

cfg = TD3Cfg(env_name)

env = envs.create(
    cfg.env_name,
    batch_size=cfg.num_envs,
    episode_length=cfg.episode_length,
    backend=cfg.backend,
)

# env = envs.training.wrap(env)

agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=cfg)

# Change this part:
key = jax.random.PRNGKey(cfg.seed)

jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)


state = jit_reset(rng=key)

action = jp.zeros(env.action_size)
total_steps = 0
start_time = time.time()


# For evaluation
eval_env = envs.create(
    cfg.env_name, batch_size=1, episode_length=cfg.episode_length, backend=cfg.backend
)
# eval_env = wrapper.wrap_for_brax_training(pg_env, episode_length=cfg.episode_length)

jit_eval_reset = jax.jit(eval_env.reset)
jit_eval_step = jax.jit(eval_env.step)

# Training metrics
eval_frequency = cfg.num_timesteps // cfg.num_evals


# while total_steps < 10:
while total_steps < cfg.num_timesteps:
    # Collect experience
    transitions = []

    # for _ in range(10):
    for _ in range(cfg.unroll_length):
        # Convert JAX observation to PyTorch tensor
        obs_torch = _jax_to_torch(state.obs).to(cfg.device)

        # Get action from agent
        a_out = agent.get_action(obs_torch)
        # action, log_prob, value = agent.get_action(obs_torch)

        # Convert action back to JAX array
        action_jax = _torch_to_jax(a_out["action"])
        # action_jax = _torch_to_jax(torch.tensor(action))

        # Step environment
        next_state = jit_step(state, action_jax)

        transition = {
            "observation": _jax_to_torch(state.obs),
            "reward": _jax_to_torch(next_state.reward),
            "next_observation": _jax_to_torch(next_state.obs),
            "done": _jax_to_torch(next_state.done),
            **a_out,
        }

        # Store transition
        transitions.append(transition)
        state = next_state

    # Convert list of transitions into a batch dictionary
    batch = {
        key: torch.stack([t[key] for t in transitions]) for key in transitions[0].keys()
    }

    # Update policy
    metrics = agent.update(batch)

    # Update total steps
    total_steps += cfg.unroll_length * cfg.num_envs

    # Evaluation
    if total_steps % eval_frequency == 0:
        eval_rng = jax.random.PRNGKey(0)
        eval_state = jit_eval_reset(eval_rng)
        eval_rewards = []

        for _ in range(cfg.episode_length):
            obs_torch = _jax_to_torch(eval_state.obs).to(cfg.device)
            a_out = agent.get_action(obs_torch)
            action_jax = _torch_to_jax(a_out["action"])
            eval_state = jit_eval_step(eval_state, action_jax)
            eval_rewards.append(eval_state.reward)

        avg_reward = np.mean(eval_rewards)

        # Calculate metrics
        steps_per_sec = total_steps / (time.time() - start_time)

        if progress_cb:
            progress_metrics = {
                "timesteps": total_steps,
                "eval/episode_reward": avg_reward,
                "speed/steps_per_sec": steps_per_sec,
                **metrics,
            }
            progress_cb(total_steps, progress_metrics)


print(" -------------- DONE -------------- ")
# # train(agent=agent, env=env, cfg=cfg)
