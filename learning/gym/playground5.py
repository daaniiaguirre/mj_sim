import collections
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import brax
import brax.envs as envs
import jax
import jax.numpy as jp
import matplotlib.pyplot as plt
import numpy as np
import torch
import tqdm
from brax.envs.wrappers.training import VmapWrapper
from ml_collections.config_dict.config_dict import ConfigDict
from mujoco_playground import registry, wrapper
from mujoco_playground._src.dm_control_suite.cartpole import Balance
from mujoco_playground._src.mjx_env import MjxEnv
from mujoco_playground._src.mjx_env import MjxEnv as Env

from learning.algos.pytorch.td3 import TD3
from utils.cfg import Cfg, TD3Cfg
from utils.learning import Agent

# Initialize storage for metrics
metrics_history = defaultdict(list)


class TrainerMJX:
    def __init__(
        self,
        env: Union[Env, str],
        agent: Agent,
        env_cfg: ConfigDict,
        cfg: Cfg,
        progress_fn: Optional[Callable[[int, Dict[str, Any]], None]] = None,
        eval_env: Optional[Union[Env, str]] = None,
    ):
        self.cfg = cfg
        self.env_cfg = env_cfg
        self.agent = agent
        self.progress_fn = progress_fn
        self.metrics_history = defaultdict(list)

        # Initialize environment
        if isinstance(env, str):
            self.env = envs.create(
                env,
                batch_size=cfg.num_envs,
                episode_length=cfg.episode_length,
                backend=cfg.backend,
            )
        else:
            self.env = env

        # Initialize evaluation environment
        if eval_env is None:
            self.eval_env = self.env
        elif isinstance(eval_env, str):
            self.eval_env = envs.create(
                eval_env,
                batch_size=cfg.num_envs,
                episode_length=cfg.episode_length,
                backend=cfg.backend,
            )
        else:
            self.eval_env = eval_env

        # Create batched PRNG key
        self.key = jax.random.PRNGKey(self.cfg.seed)
        keys = jax.random.split(self.key, self.cfg.num_envs + 1)
        self.key, env_keys = keys[0], keys[1:]

        # JIT compiled functions
        self.jit_reset = jax.jit(self.env.reset)
        self.jit_step = jax.jit(self.env.step)
        self.jit_eval_reset = jax.jit(self.eval_env.reset)
        self.jit_eval_step = jax.jit(self.eval_env.step)

        # Vectorized versions
        self.batched_reset = jax.vmap(self.jit_reset, in_axes=(0,))
        self.batched_step = jax.vmap(self.jit_step, in_axes=(0, 0))

        # Training state
        self.state = self.batched_reset(env_keys)
        self.total_steps = 0
        self.start_time = time.time()
        self.eval_frequency = 10

    def _jax_to_torch(self, tensor):
        """Convert JAX array to PyTorch tensor."""
        import torch.utils.dlpack as tpack

        return tpack.from_dlpack(tensor)

    def _torch_to_jax(self, tensor):
        """Convert PyTorch tensor to JAX array."""
        from jax.dlpack import from_dlpack

        return from_dlpack(tensor)

    def _sd_map(self, f: Callable[..., torch.Tensor], *sds: dict) -> dict:
        """Map a function over each field in StepData."""
        items = {}
        keys = sds[0].keys()
        for k in keys:
            items[k] = f(*[sd[k] for sd in sds])
        return items

    def eval_unroll(self):
        """Vectorized evaluation rollout across all environments."""
        # Create new keys for evaluation
        eval_keys = jax.random.split(self.key, self.cfg.num_envs + 1)
        self.key, env_keys = eval_keys[0], eval_keys[1:]

        state = self.batched_reset(env_keys)
        total_rewards = torch.zeros(self.cfg.num_envs, device=self.cfg.device)
        completed_episodes = torch.zeros((), device=self.cfg.device)
        episode_rewards = []

        for _ in range(self.cfg.episode_length):
            # Get actions for all environments
            with torch.no_grad():
                a_out = self.agent.get_action(self._jax_to_torch(state.obs))

            # Step all environments
            state = self.batched_step(state, self._torch_to_jax(a_out["action"]))

            # Convert rewards and dones to torch
            rewards = self._jax_to_torch(state.reward)
            dones = self._jax_to_torch(state.done)

            # Accumulate rewards
            total_rewards += rewards

            # Track completed episodes
            new_episodes = torch.sum(dones)
            completed_episodes += new_episodes

            # Store rewards for completed episodes
            if new_episodes > 0:
                episode_rewards.extend(total_rewards[dones.bool()].tolist())

            # Reset rewards for completed environments
            total_rewards = torch.where(
                dones.bool(), torch.zeros_like(total_rewards), total_rewards
            )

        # Handle any remaining incomplete episodes
        if completed_episodes == 0:
            # If no episodes completed, use current rewards
            avg_reward = torch.mean(total_rewards)
            completed_episodes = torch.tensor(1, device=self.cfg.device)
        else:
            # Use only completed episodes for average
            avg_reward = torch.tensor(np.mean(episode_rewards), device=self.cfg.device)

        return completed_episodes, avg_reward

    def train_unroll(
        self, state: envs.State, num_unrolls: int, unroll_length: int
    ) -> tuple[envs.State, dict]:
        """Vectorized training unroll across multiple environments."""
        # Initialize storage
        sd = {
            "observation": [],
            "next_observation": [],
            "action": [],
            "reward": [],
            "done": [],
        }

        for _ in range(num_unrolls):
            # Vectorized unroll
            observations = []
            actions = []
            rewards = []
            dones = []
            next_observations = []

            for _ in range(unroll_length):
                # Get actions for all environments
                a_out = self.agent.get_action(self._jax_to_torch(state.obs))

                # Store current observations and actions
                observations.append(self._jax_to_torch(state.obs))
                actions.append(a_out["action"])

                # Step all environments
                state = self.batched_step(state, self._torch_to_jax(a_out["action"]))

                # Store results
                next_observations.append(self._jax_to_torch(state.obs))
                rewards.append(self._jax_to_torch(state.reward))
                dones.append(self._jax_to_torch(state.done))

            # Stack the unroll
            unroll = {
                "observation": torch.stack(observations),
                "action": torch.stack(actions),
                "next_observation": torch.stack(next_observations),
                "reward": torch.stack(rewards),
                "done": torch.stack(dones),
            }

            # Append to main storage
            for key in sd.keys():
                sd[key].append(unroll[key])

        # Stack all unrolls
        sd = {k: torch.stack(v) for k, v in sd.items()}
        return state, sd

    def train(self):
        sps = 0
        total_steps = 0
        total_loss = 0

        for eval_i in tqdm.tqdm(range(self.eval_frequency + 1)):
            if self.progress_fn:
                t = time.time()
                with torch.no_grad():
                    episode_count, episode_reward = self.eval_unroll()

                duration = time.time() - t
                episode_avg_length = (
                    self.cfg.num_envs * self.cfg.episode_length / max(episode_count, 1)
                )
                eval_sps = self.cfg.num_envs * self.cfg.episode_length / duration

                progress = {
                    "eval/episode_reward": float(episode_reward.cpu().numpy()),
                    "eval/completed_episodes": float(episode_count.cpu().numpy()),
                    "eval/avg_episode_length": float(episode_avg_length),
                    "speed/sps": sps,
                    "speed/eval_sps": eval_sps,
                    "losses/total_loss": total_loss,
                }

                # Append metrics to history
                for key, value in progress.items():
                    self.metrics_history[key].append(value)

                self.progress_fn(total_steps, self.metrics_history)

            if eval_i == self.eval_frequency:
                break

            # Reset environments
            keys = jax.random.split(self.key, self.cfg.num_envs + 1)
            self.key, env_keys = keys[0], keys[1:]
            state = self.batched_reset(env_keys)

            num_steps = (
                self.cfg.batch_size * self.cfg.num_minibatches * self.cfg.unroll_length
            )
            num_epochs = self.cfg.num_timesteps // (num_steps * self.eval_frequency)
            num_unrolls = (
                self.cfg.batch_size * self.cfg.num_minibatches // self.cfg.num_envs
            )

            total_loss = 0
            t = time.time()

            for _ in range(num_epochs):
                state, td = self.train_unroll(
                    state,
                    num_unrolls,
                    self.cfg.unroll_length,
                )

                # Reorganize data
                def unroll_first(data):
                    data = data.swapaxes(0, 1)
                    return data.reshape([data.shape[0], -1] + list(data.shape[3:]))

                td = self._sd_map(unroll_first, td)

                # Update agent
                for _ in range(self.cfg.num_update_epochs):
                    # Shuffle and batch the data
                    with torch.no_grad():
                        permutation = torch.randperm(
                            td["observation"].shape[1],
                            device=self.cfg.device,
                        )

                    def shuffle_batch(data: torch.Tensor) -> torch.Tensor:
                        data = data[:, permutation]
                        data = data.reshape(
                            [data.shape[0], self.cfg.num_minibatches, -1]
                            + list(data.shape[2:])
                        )
                        return data.swapaxes(0, 1)

                    epoch_td = self._sd_map(shuffle_batch, td)

                    for minibatch_i in range(self.cfg.num_minibatches):
                        td_minibatch = self._sd_map(lambda d: d[minibatch_i], epoch_td)
                        metrics = self.agent.update(td_minibatch)
                        total_loss += metrics.get("total_loss", 0)

            duration = time.time() - t
            total_steps += num_epochs * num_steps
            total_loss = total_loss / (
                num_epochs * self.cfg.num_update_epochs * self.cfg.num_minibatches
            )
            sps = num_epochs * num_steps / duration


# Environment and training configuration
env_name = "CartpoleBalance"
cfg = TD3Cfg(env_name)
env = registry.load(env_name)

cfg.num_envs = 1024
cfg.episode_length = 1000
cfg.device = "cuda"
cfg.num_timesteps = 30_000_000
cfg.unroll_length = 5
cfg.batch_size = 1024
cfg.num_minibatches = 32
cfg.num_update_epochs = 4
cfg.reward_scaling = 0.1
cfg.entropy_cost = 1e-2
cfg.discounting = 0.97
cfg.learning_rate = 3e-4

env: MjxEnv = VmapWrapper(env=env, batch_size=cfg.num_envs)
env_cfg: ConfigDict = registry.get_default_config(env_name)
agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=cfg)


def progress_fn(total_steps, metrics):
    print(f"Step {total_steps}: Reward={metrics['eval/episode_reward'][-1]:.2f}")


# Create and run trainer
trainer = TrainerMJX(
    env=env, agent=agent, cfg=cfg, env_cfg=env_cfg, progress_fn=progress_fn
)
trainer.train()

# Save trained agent
agent.save("tmp")
