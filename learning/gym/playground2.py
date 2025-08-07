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
from brax.envs import Env
from mujoco_playground import registry, wrapper
from mujoco_playground._src.dm_control_suite.cartpole import Balance

from learning.algos.pytorch.td3 import TD3
from utils.cfg import Cfg, TD3Cfg
from utils.learning import Agent

# Initialize storage for metrics
metrics_history = defaultdict(list)


class Trainer:
    def __init__(
        self,
        env: Union[Env, str],
        agent: Agent,
        cfg: Cfg,
        progress_fn: Optional[Callable[[int, Dict[str, Any]], None]] = None,
        eval_env: Optional[Union[Env, str]] = None,
    ):
        self.cfg = cfg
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

        # JIT compiled functions
        self.jit_reset = jax.jit(self.env.reset)
        self.jit_step = jax.jit(self.env.step)
        self.jit_eval_reset = jax.jit(self.eval_env.reset)
        self.jit_eval_step = jax.jit(self.eval_env.step)

        # Training state
        self.key = jax.random.PRNGKey(self.cfg.seed)
        self.state = self.jit_reset(rng=self.key)
        self.total_steps = 0
        self.start_time = time.time()

        self.eval_frequency = 10
        # self.eval_frequency = cfg.num_timesteps // cfg.num_evals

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
        # keys = sds[0]._asdict().keys()
        for k in keys:
            items[k] = f(*[sd[k] for sd in sds])
            # items[k] = f(*[sd._asdict()[k] for sd in sds])
        return items
        # return dict(**items)
        # return StepData(**items)

    def eval_unroll(self):
        # def eval_unroll(self, agent: Agent, env, length):
        """Return number of episodes and average reward for a single unroll."""
        state: envs.State = self.jit_reset(self.key)
        episodes = torch.zeros((), device=self.cfg.device)
        episode_reward = torch.zeros((), device=self.cfg.device)
        for _ in range(self.cfg.episode_length):
            a_out = self.agent.get_action(self._jax_to_torch(state.obs))
            state = self.jit_step(
                state,
                # observation, reward, done, _ = self.jit_step(
                # observation, reward, done, _ = self.jit_step(
                self._torch_to_jax(a_out["action"]),
            )
            episodes += torch.sum(self._jax_to_torch(state.done))
            # episodes += torch.sum(done)
            episode_reward += torch.sum(self._jax_to_torch(state.reward))
            # episode_reward += torch.sum(reward)
        return episodes, episode_reward / episodes

    def train_unroll(
        self, state: envs.State, num_unrolls: int, unroll_length: int
    ) -> tuple[envs.State, dict]:
        """Return step data over multple unrolls."""
        sd = {}
        for _ in range(num_unrolls):
            one_unroll = {
                "observation": [],
                # "observation": [self._jax_to_torch(state.obs)],
                "next_observation": [],
                "reward": [],
                "done": [],
            }
            for _ in range(unroll_length):
                a_out = self.agent.get_action(self._jax_to_torch(state.obs))

                for key, value in a_out.items():
                    if key not in one_unroll:
                        one_unroll[key] = []
                    one_unroll[key].append(value)

                one_unroll["observation"].append(self._jax_to_torch(state.obs))

                state = self.jit_step(state, self._torch_to_jax(a_out["action"]))

                one_unroll["next_observation"].append(self._jax_to_torch(state.obs))
                # observation, reward, done, info = self.jit_step(a_out["action"])
                # observation, reward, done, info = self.jit_step(a_out["action"])
                # observation, reward, done, info = env.step(Agent.dist_postprocess(action))
                # observation, reward, done, info = env.step(Agent.dist_postprocess(action))
                # one_unroll["action"].append(a_out["action"])
                one_unroll["reward"].append(self._jax_to_torch(state.reward))
                # one_unroll["reward"].append(reward)
                one_unroll["done"].append(self._jax_to_torch(state.done))
                # one_unroll["done"].append(done)

            one_unroll = {k: torch.stack(v) for k, v in one_unroll.items()}
            # Initialize any new keys in the main storage
            for key in one_unroll.keys():
                if key not in sd:
                    sd[key] = []
            # Append the current unroll to the main storage
            for key in sd.keys():
                sd[key].append(
                    one_unroll.get(key, torch.zeros_like(one_unroll["observation"]))
                )

        # Stack all unrolls
        sd = {k: torch.stack(v) for k, v in sd.items()}
        return state, sd

        # one_unroll.truncation.append(info["truncation"])
        #     print(f"{one_unroll.keys()=}")
        #     one_unroll = self._sd_map(torch.stack, one_unroll)
        #     print(f"{one_unroll.keys()=}")
        #     sd = self._sd_map(lambda x, y: x + [y], sd, one_unroll)
        #     print(f"{sd.keys()=}")
        #     quit()
        # td = self._sd_map(torch.stack, sd)
        # return state, td

    def train(self):
        sps = 0
        total_steps = 0
        total_loss = 0

        for eval_i in tqdm.tqdm(range(self.eval_frequency + 1)):
            if self.progress_fn:
                t = time.time()
                with torch.no_grad():
                    episode_count, episode_reward = self.eval_unroll(
                        # agent, env, self.cfg.episode_length
                    )
                duration = time.time() - t
                # TODO: only count stats from completed episodes
                episode_avg_length = (
                    self.cfg.num_envs * self.cfg.episode_length / episode_count
                )
                eval_sps = self.cfg.num_envs * self.cfg.episode_length / duration
                progress = {
                    "eval/episode_reward": episode_reward,
                    "eval/completed_episodes": episode_count,
                    "eval/avg_episode_length": episode_avg_length,
                    "speed/sps": sps,
                    "speed/eval_sps": eval_sps,
                    "losses/total_loss": total_loss,
                }
                self.progress_fn(total_steps, progress)

            if eval_i == self.eval_frequency:
                break

            state: envs.State = self.jit_reset(self.key)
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
                    # agent, env, state, num_unrolls, self.cfg.unroll_length
                )

                # make unroll first
                def unroll_first(data):
                    data = data.swapaxes(0, 1)
                    return data.reshape([data.shape[0], -1] + list(data.shape[3:]))

                td = self._sd_map(unroll_first, td)

                # update normalization statistics
                # TODO: add observation normalization

                for _ in range(self.cfg.num_update_epochs):
                    # shuffle and batch the data
                    with torch.no_grad():
                        permutation = torch.randperm(
                            td["observation"].shape[1],
                            device=self.cfg.device,
                            # td.observation.shape[1], device=self.cfg.device
                        )

                    def shuffle_batch(data):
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

                        # loss = agent.loss(td_minibatch._asdict())
                        # optimizer.zero_grad()
                        # loss.backward()
                        # optimizer.step()
                        # total_loss += loss

            duration = time.time() - t
            total_steps += num_epochs * num_steps
            total_loss = total_loss / (
                num_epochs * self.cfg.num_update_epochs * self.cfg.num_minibatches
            )
            sps = num_epochs * num_steps / duration


env_name = "inverted_pendulum"
# env_name = "CartpoleBalance"

# pg_env = registry.load(env_name)

# env = wrapper.wrap_for_brax_training(pg_env)

cfg = TD3Cfg(env_name)

cfg.num_envs = 2048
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


env = envs.create(
    cfg.env_name,
    batch_size=cfg.num_envs,
    episode_length=cfg.episode_length,
    backend=cfg.backend,
)

# env = envs.training.wrap(env)

agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=cfg)


def progress_fn(total_steps, metrics):
    print(f"Step {total_steps}: Reward={metrics['eval/episode_reward']:.2f}")


trainer = Trainer(env=env, agent=agent, cfg=cfg, progress_fn=progress_fn)

trainer.train()

# Change this part:
# key = jax.random.PRNGKey(cfg.seed)

# jit_reset = jax.jit(env.reset)
# jit_step = jax.jit(env.step)


# state = jit_reset(rng=key)

# action = jp.zeros(env.action_size)
# total_steps = 0
# start_time = time.time()


# # For evaluation
# eval_env = envs.create(
#     cfg.env_name, batch_size=1, episode_length=cfg.episode_length, backend=cfg.backend
# )
# # eval_env = wrapper.wrap_for_brax_training(pg_env, episode_length=cfg.episode_length)

# jit_eval_reset = jax.jit(eval_env.reset)
# jit_eval_step = jax.jit(eval_env.step)

# # Training metrics
# eval_frequency = cfg.num_timesteps // cfg.num_evals


# sps = 0
# total_steps = 0
# total_loss = 0
# for eval_i in range(eval_frequency + 1):
#     if progress_fn:
#         t = time.time()
#         with torch.no_grad():
#             episode_count, episode_reward = eval_unroll(agent, env, cfg.episode_length)
#         duration = time.time() - t
#         # TODO: only count stats from completed episodes
#         episode_avg_length = cfg.num_envs * cfg.episode_length / episode_count
#         eval_sps = cfg.num_envs * cfg.episode_length / duration
#         progress = {
#             "eval/episode_reward": episode_reward,
#             "eval/completed_episodes": episode_count,
#             "eval/avg_episode_length": episode_avg_length,
#             "speed/sps": sps,
#             "speed/eval_sps": eval_sps,
#             "losses/total_loss": total_loss,
#         }
#         progress_fn(total_steps, progress)

#     if eval_i == eval_frequency:
#         break

#     observation = env.reset(key)
#     num_steps = cfg.batch_size * cfg.num_minibatches * cfg.unroll_length
#     num_epochs = cfg.num_timesteps // (num_steps * eval_frequency)
#     num_unrolls = cfg.batch_size * cfg.num_minibatches // cfg.num_envs
#     total_loss = 0
#     t = time.time()
#     for _ in range(num_epochs):
#         observation, td = train_unroll(
#             agent, env, observation, num_unrolls, cfg.unroll_length
#         )

#         # make unroll first
#         def unroll_first(data):
#             data = data.swapaxes(0, 1)
#             return data.reshape([data.shape[0], -1] + list(data.shape[3:]))

#         td = sd_map(unroll_first, td)

#         # update normalization statistics
#         # agent.update_normalization(td.observation)

#         for _ in range(cfg.num_update_epochs):
#             # shuffle and batch the data
#             with torch.no_grad():
#                 permutation = torch.randperm(td.observation.shape[1], device=cfg.device)

#             def shuffle_batch(data):
#                 data = data[:, permutation]
#                 data = data.reshape(
#                     [data.shape[0], cfg.num_minibatches, -1] + list(data.shape[2:])
#                 )
#                 return data.swapaxes(0, 1)

#             epoch_td = sd_map(shuffle_batch, td)

#         for minibatch_i in range(cfg.num_minibatches):
#             td_minibatch = sd_map(lambda d: d[minibatch_i], epoch_td)

#             agent.update(td_minibatch)

#             # loss = agent.loss(td_minibatch._asdict())
#             # optimizer.zero_grad()
#             # loss.backward()
#             # optimizer.step()
#             # total_loss += loss

#     duration = time.time() - t
#     total_steps += num_epochs * num_steps
#     total_loss = total_loss / (num_epochs * cfg.num_update_epochs * cfg.num_minibatches)
#     sps = num_epochs * num_steps / duration
# print(" -------------- DONE -------------- ")
# # # train(agent=agent, env=env, cfg=cfg)
