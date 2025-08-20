import collections
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import brax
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
from mujoco_playground._src.dm_control_suite.cheetah import Run

# import brax.envs as envs
from mujoco_playground._src.mjx_env import MjxEnv, State
from mujoco_playground._src.mjx_env import MjxEnv as Env

from learning.algos.pytorch.ibrl import IBRL
from learning.algos.pytorch.ppo import PPO
from learning.algos.pytorch.td3 import TD3
from utils.cfg import Cfg, IBRLCfg, TD3Cfg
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
                batch_size=cfg.num_eval_envs,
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

        process_id = jax.process_index()
        process_count = jax.process_count()
        local_device_count = jax.local_device_count()
        local_devices_to_use = local_device_count

        # Training state
        self.key = jax.random.PRNGKey(self.cfg.seed)
        global_key, local_key = jax.random.split(self.key)
        del self.key

        local_key = jax.random.fold_in(local_key, process_id)
        local_key, self.key_env, self.eval_key = jax.random.split(local_key, 3)
        # key_networks should be global, so that networks are initialized the same
        # way for different processes.
        key_policy, key_value = jax.random.split(global_key)
        del global_key

        from jax import numpy as jnp

        self.key_envs = jax.random.split(
            self.key_env, self.cfg.num_envs // process_count
        )
        self.key_envs = jnp.reshape(
            self.key_envs, (local_devices_to_use, -1) + self.key_envs.shape[1:]
        )

        self.eval_keys = jax.random.split(
            self.eval_key, self.cfg.num_envs // process_count
        )
        self.eval_keys = jnp.reshape(
            self.eval_keys, (local_devices_to_use, -1) + self.eval_keys.shape[1:]
        )

        self.jit_reset = jax.vmap(self.jit_reset)
        self.jit_step = jax.vmap(self.jit_step)

        self.jit_eval_reset = jax.vmap(self.jit_eval_reset)
        self.jit_eval_step = jax.vmap(self.jit_eval_step)
        # self.eval_state = jax.vmap(self.jit_eval_reset)(rng=self.eval_keys)

        # self.state = jax.vmap(self.jit_reset)(rng=key_envs)

        self.total_steps = 0
        self.start_time = time.time()

        # self.eval_frequency = 50
        # self.eval_frequency = cfg.num_timesteps // cfg.num_evals

        self.eval_frequency = max(
            1,  # Ensure at least 1 evaluation
            min(
                cfg.num_timesteps // cfg.num_evals,
                cfg.num_timesteps
                // (cfg.batch_size * cfg.num_minibatches * cfg.unroll_length),
            ),
        )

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
        # print(f"{self.eval_keys[0].shape=}")
        print(f"{self.eval_keys.shape=}")
        state: State = self.jit_eval_reset(self.eval_keys)
        # state: envs.State = self.jit_eval_reset(self.eval_keys)
        # state: envs.State = self.jit_reset(self.key)
        episodes = torch.zeros((), device=self.cfg.device)
        # episode_reward = torch.zeros(size=(), device=self.cfg.device)

        for i in range(self.cfg.episode_length - 1):
            # print(f"{state.obs.shape=}")
            a_out = self.agent.get_action(self._jax_to_torch(state.obs))

            # print(f"{env.mj_model.actuator_ctrlrange=}")
            # print(a_out["action"])
            # quit()

            state = self.jit_eval_step(
                # state = self.jit_step(
                state,
                # observation, reward, done, _ = self.jit_step(
                # observation, reward, done, _ = self.jit_step(
                self._torch_to_jax(a_out["action"]),
            )
            episodes += torch.sum(self._jax_to_torch(state.done))

            if i == 0:
                episode_reward = self._jax_to_torch(state.reward)
                # print(episode_reward)
                # quit()

            # print(f"{episode_reward.shape=}")
            # quit()

            episode_reward = torch.vstack(
                [episode_reward, self._jax_to_torch(state.reward)]
            )
            # episode_reward += torch.sum(self._jax_to_torch(state.reward))
        # print(f"{episode_reward.shape=}")

        mean_reward = torch.mean(torch.sum(episode_reward, axis=0))
        std_reward = torch.mean(torch.std(episode_reward, axis=0))

        if torch.isclose(episodes, torch.tensor(0.0), atol=1e-8).all():
            return mean_reward, std_reward
        else:
            return mean_reward / episodes, std_reward / episodes

    def train_unroll(
        self, state: State, num_unrolls: int, unroll_length: int
    ) -> tuple[State, dict]:
        """Return step data over multple unrolls."""
        sd = {}
        print(f"{num_unrolls=}")
        print(f"{unroll_length=}")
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
                # print(f"[3.a] {self._jax_to_torch(state.obs).shape=}")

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
            # print(f"[3.0]: {one_unroll['observation'].shape=}")
            # quit()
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
        print(" →", sd["action"].shape)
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
                    # episode_count, episode_avg_length = self.eval_unroll(
                    #     # agent, env, self.cfg.episode_length
                    # )
                    eval_episode_reward_mean, eval_episode_reward_std = (
                        self.eval_unroll(
                            # agent, env, self.cfg.episode_length
                        )
                    )
                duration = time.time() - t
                # TODO: only count stats from completed episodes
                # episode_avg_length = (
                #     self.cfg.num_envs * self.cfg.episode_length / episode_count
                # )
                eval_sps = self.cfg.num_envs * self.cfg.episode_length / duration

                progress = {
                    "eval/episode_reward": eval_episode_reward_mean.item(),
                    "eval/episode_reward_std": eval_episode_reward_std.item(),
                    # "eval/episode_reward": episode_avg_length,
                    # "eval/completed_episodes": episode_count,
                    # "eval/avg_episode_length": episode_avg_length,
                    "speed/sps": sps,
                    "speed/eval_sps": eval_sps,
                    "losses/total_loss": total_loss,
                }

                # Append metrics to history before calling progress_fn
                # for key, value in progress.items():
                #     self.metrics_history[key].append(value)

                self.progress_fn(total_steps, progress)
                # self.progress_fn(total_steps, self.metrics_history)

                # progress = {
                #     "eval/episode_reward": episode_reward,
                #     "eval/completed_episodes": episode_count,
                #     "eval/avg_episode_length": episode_avg_length,
                #     "speed/sps": sps,
                #     "speed/eval_sps": eval_sps,
                #     "losses/total_loss": total_loss,
                # }
                # self.progress_fn(total_steps, progress)

            if eval_i == self.eval_frequency:
                break

            state: envs.State = self.jit_reset(self.key_envs)
            num_steps = (
                self.cfg.batch_size * self.cfg.num_minibatches * self.cfg.unroll_length
            )
            print(
                f"{num_steps=}\n",
                f"{self.eval_frequency=}\n",
                f"{self.cfg.num_timesteps=}\n",
                f"{num_steps * self.eval_frequency=}\n",
                f"{self.cfg.num_timesteps // (num_steps * self.eval_frequency)=}\n",
                f"{self.cfg.unroll_length=}\n",
                f"{num_steps=}\n",
                f"{self.cfg.batch_size=}\n",
            )
            num_epochs = self.cfg.num_timesteps // (num_steps * self.eval_frequency)

            num_unrolls = (
                self.cfg.batch_size * self.cfg.num_minibatches // self.cfg.num_envs
            )
            # num_unrolls = 32
            total_loss = 0
            t = time.time()
            # print(f"{self.cfg.unroll_length=}")
            for _ in range(num_epochs):
                # td: []

                state, td = self.train_unroll(
                    state,
                    num_unrolls,
                    self.cfg.unroll_length,
                    # agent, env, state, num_unrolls, self.cfg.unroll_length
                )
                # print(f"{td["action"].shape=}")
                # quit()

                # make unroll first
                def unroll_first(data):
                    data = data.swapaxes(0, 1)
                    return data.reshape([data.shape[0], -1] + list(data.shape[3:]))

                # print(f"[3.1]: {td["observation"].shape=}")
                td = self._sd_map(unroll_first, td)
                # print(f"[3.2]: {td["observation"].shape=}")
                # print(f"[3.2]: {td["action"].shape=}")

                # update normalization statistics
                # TODO: add observation normalization

                for _ in range(self.cfg.num_update_epochs):
                    # shuffle and batch the data
                    with torch.no_grad():
                        permutation = torch.randperm(
                            td["observation"].shape[1],
                            # td["observation"].shape[1],
                            device=self.cfg.device,
                            # td.observation.shape[1], device=self.cfg.device
                        )

                    # print(f"{permutation=}", f"{len(permutation)=}")

                    def shuffle_batch(data: torch.Tensor) -> torch.Tensor:
                        """

                        this takes for each key i.e. 'observations'
                        and shuffles the array.

                        so data.shape → [n_obs, num_minibatch, world]

                        """
                        # print(f"\t{data.shape=}")
                        data = data[:, permutation]
                        # print(f"shuffle: {data.shape=}")
                        # quit()
                        # print(
                        #     [data.shape[0], self.cfg.num_minibatches, -1]
                        #     + list(data.shape[2:])
                        # )
                        # data = data.reshape(
                        #     [data.shape[0], self.cfg.num_minibatches, -1]
                        #     + list(data.shape[2:])
                        # )
                        return data.swapaxes(0, 1)

                    # print(f"[3.3]: {td["observation"].shape=}")

                    # [ unroll_length, num_minibatches / 2, num_envs, o/a ]
                    # print(td["observation"].shape)
                    # quit()
                    # print(f"{td.keys()}")

                    epoch_td = self._sd_map(shuffle_batch, td)

                    for minibatch_i in range(self.cfg.num_minibatches - 1):
                        # print("epoch td")
                        # print(f"\t{epoch_td["observation"].shape=}")
                        # TODO : perform td on minibatches for finished training loop!?
                        # current dims : 32 x unroll_length x nw x 1
                        # print(f"{epoch_td["action"].shape=}")
                        # print(minibatch_i)
                        # td_minibatch = self._sd_map(lambda d: d[minibatch_i], epoch_td)
                        # print(f"{td_minibatch["action"].shape=}")
                        # quit()

                        # in notebook we find that epoch_td.shape = epoch_td.observation.shape=torch.Size([32, 6, 1024, 27])
                        # for ant. This translates to [minibatchsize, x, batchsize, n_obs]

                        # print("td minibatch")
                        # print("\t", td_minibatch["observation"].shape)
                        metrics = self.agent.update(epoch_td)
                        # metrics = self.agent.update(td_minibatch)

                        # loss = agent.loss(td_minibatch._asdict())
                        # optimizer.zero_grad()
                        # loss.backward()
                        # optimizer.step()
                        # total_loss += loss

            duration = time.time() - t

            print(total_steps, num_epochs, num_steps)

            total_steps += num_epochs * num_steps

            print(num_epochs, self.cfg.num_update_epochs, self.cfg.num_minibatches)

            total_loss = total_loss / (
                num_epochs * self.cfg.num_update_epochs * self.cfg.num_minibatches
            )
            sps = num_epochs * num_steps / duration


# if __name__ == "__main__":
#     # mjx = True
#     # td3 = False
#     td3 = True

#     # TODO: how to list all names of envs (dm_control_suite)
#     from mujoco_playground._src.dm_control_suite import _envs

#     print("names of all control suite envs:")
#     for n in _envs.keys():
#         print(f"\t{n}")

#     def config_override(cfg: TD3Cfg):
#         cfg.seed = 0
#         # cfg.num_timesteps = 2_000_000
#         # cfg.num_evals = 20
#         cfg.reward_scaling = 1
#         cfg.episode_length = 1000
#         cfg.normalize_observations = True
#         cfg.discounting = 0.97
#         cfg.learning_rate = 3e-4
#         # cfg.adam_eps = 1e-5
#         # cfg.num_envs = 128
#         # cfg.num_eval_envs = 128
#         # cfg.batch_size = 64
#         cfg.grad_updates_per_step = 50
#         cfg.alpha = 2.5
#         cfg.max_replay_size = 1_000_000
#         # cfg.min_replay_size = 8192
#         # cfg.policy_hidden_layer_sizes = [256, 256]
#         cfg.num_envs = 2048 // 2
#         # cfg.num_eval_envs = 100
#         # cfg.episode_length = 1000
#         # cfg.device = "cuda"
#         cfg.num_timesteps = 30_000_000
#         # cfg.unroll_length = 10
#         cfg.unroll_length = 5
#         cfg.batch_size = 1024 // 2
#         # # cfg.num_minibatches = 16
#         cfg.num_minibatches = 64
#         cfg.num_update_epochs = 4
#         # cfg.num_update_epochs = 4
#         # cfg.reward_scaling = 0.1
#         # cfg.entropy_cost = 1e-2
#         # cfg.discounting = 0.97
#         # cfg.learning_rate = 3e-4
#         return cfg

#     # if mjx:
#     # env_name = "CheetahRun"
#     env_name = "CartpoleBalance"
#     env = registry.load(env_name)
#     td3_cfg = TD3Cfg(env_name)

#     td3_cfg = config_override(td3_cfg)

#     # env: MjxEnv = VmapWrapper(env=env, batch_size=td3_cfg.num_envs)
#     env: MjxEnv = wrapper.wrap_for_brax_training(env=env)

#     # env = envs.training.wrap(env)

#     env_cfg: ConfigDict = registry.get_default_config(env_name)

#     # env = wrapper.wrap_for_brax_training(env=env, episode_length=td3_cfg.episode_length)

#     # else:
#     #     env_name = "inverted_pendulum"
#     #     td3_cfg = TD3Cfg(env_name)
#     #     td3_cfg = config_override(td3_cfg)
#     #     env = envs.create(
#     #         td3_cfg.env_name,
#     #         batch_size=td3_cfg.num_envs,
#     #         episode_length=td3_cfg.episode_length,
#     #         backend=td3_cfg.backend,
#     #     )
#     #     env_cfg: ConfigDict = registry.get_default_config("CartpoleBalance")
#     # env_cfg: ConfigDict = registry.get_default_config(env_name)

#     # td3_cfg.num_envs = 100

#     # env = envs.create(
#     #     cfg.env_name,
#     #     batch_size=cfg.num_envs,
#     #     episode_length=cfg.episode_length,
#     #     swing_up=True,
#     #     sparse=False,
#     # )

#     if td3:
#         agent = TD3(
#             obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg
#         )
#     else:
#         agent = PPO(
#             obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg
#         )
#     # else:
#     #     ibrl_cfg = IBRLCfg(env_name, il_config=td3_cfg, rl_config=td3_cfg)

#     #     rl_agent = TD3(
#     #         obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg
#     #     )
#     #     il_agent = TD3(
#     #         obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg
#     #     )

#     #     il_agent.load("tmp")

#     #     agent = IBRL(rl_policy=rl_agent, il_policy=il_agent, cfg=ibrl_cfg)

#     metrics_history = {"eval/episode_reward": [], "total_steps": []}

#     def progress_fn(total_steps, metrics):
#         metrics_history["eval/episode_reward"].append(metrics["eval/episode_reward"])
#         metrics_history["total_steps"].append(total_steps)
#         # print(metrics_history["eval/episode_reward"])
#         plt.plot(metrics_history["total_steps"], metrics_history["eval/episode_reward"])
#         plt.savefig("tmp/test3.png")
#         plt.cla()
#         print(
#             f"Step {total_steps}: μ Reward={metrics['eval/episode_reward']:.2f} σ Reward={metrics['eval/episode_reward_std']:.2f}"
#         )
#         # print(f"Step {total_steps}: Reward={metrics['eval/episode_reward'][-1]:.2f}")

#     trainer = TrainerMJX(
#         env=env, agent=agent, cfg=td3_cfg, env_cfg=env_cfg, progress_fn=progress_fn
#     )

#     trainer.train()

#     agent.save("tmp", filename="td3_checkpoint_mjx.pth")
