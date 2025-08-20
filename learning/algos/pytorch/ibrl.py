import copy
import itertools
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from brax import envs
from ml_collections.config_dict import ConfigDict
from torch import optim

# from learning.algos.pytorch.ppo import PPO
from learning.algos.pytorch.td3 import TD3
from learning.algos.utils.replay_buffer import ReplayBuffer
from learning.envs.humanoid_running import HumanoidRunning
from utils.cfg import IBRLCfg, TD3Cfg
from utils.learning import Agent

IBRL_DEFAULT_CONFIG = ConfigDict(
    {
        "smooth_clip": 0.1,
        "soft_strategy": True,
        "smooth_noise": 1.0,
        "noise_clip": 0.5,
        "policy_noise": 0.2,
        "discounting": 0.97,  # discounting factor, also known as gamma
        "device": "cuda",  # the device on which the computations are made
        "unroll_length": 10,
        "num_minibatches": 24,
        "num_evals": 5,
        "num_timesteps": 30_000_000,
        "num_envs": 1024,
        "seed": 0,
        "max_replay_size": 1_000_000,
        "policy_hidden_layer_sizes": [256, 256],
        "value_hidden_layer_sizes": [256, 256],
        "gradient_steps": 1,  # gradient steps
        "batch_size": 256,  # training batch size
        "discount_factor": 0.99,  # discount factor (gamma)
        "polyak": 0.005,  # soft update hyperparameter (tau)
        "soft_update_beta": 0.2,
        "actor_learning_rate": 1e-4,  # actor learning rate, Paper:1e-4
        "critic_learning_rate": 1e-4,  # critic learning rate, Paper:1e-4
        "learning_rate_scheduler": True,  # learning rate scheduler class (see torch.optim.lr_scheduler)
        "learning_rate_scheduler_kwargs": {
            "step_size": 1,
            "gamma": 0.9,
        },  # learning rate scheduler's kwargs (e.g. {"step_size": 1e-3})
        "state_preprocessor": None,  # state preprocessor class (see skrl.resources.preprocessors)
        "state_preprocessor_kwargs": {},  # state preprocessor's kwargs (e.g. {"size": env.observation_space})
        "random_timesteps": 0,  # random exploration steps
        "learning_starts": 0,  # learning starts after this many steps
        "grad_norm_clip": 0,  # clipping coefficient for the norm of the gradients
        "exploration": {
            "noise": None,  # exploration noise
            "initial_scale": 1.0,  # initial scale for the noise
            "final_scale": 1e-3,  # final scale for the noise
            "timesteps": None,  # timesteps for the noise decay
        },
        "policy_delay": 2,  # policy delay update with respect to critic update
        "smooth_regularization_noise": None,  # smooth noise for regularization
        "smooth_regularization_clip": 0.1,  # clip for smooth regularization
        "rewards_shaper": None,  # rewards shaping function: Callable(reward, timestep, timesteps) -> reward
        "experiment": {
            "directory": "",  # experiment's parent directory
            "experiment_name": "",  # experiment name
            "write_interval": 500,  # TensorBoard writing interval (timesteps)
            "checkpoint_interval": 1000,  # interval for checkpoints (timesteps)
            "store_separately": False,  # whether to store checkpoints separately
            "wandb": False,  # whether to use Weights & Biases
            "wandb_kwargs": {},  # wandb kwargs (see https://docs.wandb.ai/ref/python/init)
        },
    }
)


logger = logging.getLogger(__name__)

logger.setLevel(level=logging.INFO)


class IBRL(Agent):
    # class IBRL(nn.Module):
    """IBRL Agent with similar structure to PPO but with IBRL-specific components."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        rl_agent: nn.Module,
        il_agent: nn.Module,
        expert_memory: Union[dict, str, Path, ReplayBuffer],
        cfg: IBRLCfg,
    ):
        super(IBRL, self).__init__()

        self.cfg = cfg

        # Hyperparameters
        self._soft_update_beta = self.cfg.soft_update_beta
        self._policy_delay = self.cfg.policy_delay
        self._smooth_noise = self.cfg.smooth_noise
        self._smooth_clip = self.cfg.smooth_clip
        self._polyak = self.cfg.polyak
        self._discounting = cfg.discounting
        self.device = cfg.device
        self._gradient_steps = self.cfg.gradient_steps
        self._discount_factor = self.cfg.discount_factor
        self._critic_learning_rate = self.cfg.critic_learning_rate
        self._grad_norm_clip = self.cfg.grad_norm_clip
        self._learning_rate_scheduler = self.cfg.learning_rate_scheduler
        self._learning_rate_scheduler_cfg = self.cfg.learning_rate_scheduler_kwargs
        self._exploration_cfg = self.cfg.exploration
        self._exploration_noise = self._exploration_cfg.noise
        self._random_timesteps = self.cfg.random_timesteps
        self._exploration_final_scale = self._exploration_cfg.final_scale
        self._exploration_initial_scale = self._exploration_cfg.initial_scale

        self.rl_policy = rl_agent
        self.il_policy = il_agent

        self.il_policy.policy.to(self.device)

        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self.memory = ReplayBuffer()
        self.expert_memory = expert_memory

        # Value networks (twin critics)

        self.critic1 = self._build_network(
            [obs_dim + action_dim] + self.cfg.value_hidden_layer_sizes + [1]
        ).to(self.cfg.device)
        self.critic2 = self._build_network(
            [obs_dim + action_dim] + self.cfg.value_hidden_layer_sizes + [1]
        ).to(self.cfg.device)

        # Target networks
        self.target_rl_policy: nn.Module = copy.deepcopy(self.rl_policy).to(
            self.cfg.device
        )
        self.target_critic1: nn.Module = copy.deepcopy(self.critic1).to(self.cfg.device)
        self.target_critic2: nn.Module = copy.deepcopy(self.critic2).to(self.cfg.device)

        # Freeze target networks
        for param in self.target_rl_policy.parameters():
            param.requires_grad = False
        for param in self.target_critic1.parameters():
            param.requires_grad = False
        for param in self.target_critic2.parameters():
            param.requires_grad = False

        # Normalization
        self.num_steps = torch.zeros((), device=self.cfg.device)
        self.running_mean = torch.zeros(
            self.cfg.policy_hidden_layer_sizes[0], device=self.cfg.device
        )
        self.running_variance = torch.zeros(
            cfg.policy_hidden_layer_sizes[0], device=self.cfg.device
        )

        self.critic_optimizer = torch.optim.Adam(
            itertools.chain(self.critic1.parameters(), self.critic2.parameters()),
            lr=self._critic_learning_rate,
        )

        self.rl_policy_optimizer: torch.optim.Optimizer = self.rl_policy.actor_optimizer

        if self._learning_rate_scheduler:
            self.rl_policy_scheduler = optim.lr_scheduler.StepLR(
                self.rl_policy_optimizer,
                step_size=self._learning_rate_scheduler_cfg.step_size,
                gamma=self._learning_rate_scheduler_cfg.gamma,
            )
            self.critic_scheduler = optim.lr_scheduler.StepLR(
                self.critic_optimizer,
                step_size=self._learning_rate_scheduler_cfg.step_size,
                gamma=self._learning_rate_scheduler_cfg.gamma,
            )

        # Counters
        self._critic_update_counter = 0

        # Pretrain
        self.pre_train = True

        logger.info("ibrl init successful...")

    def _post_init(self) -> None:
        # Load expert memory
        if isinstance(self.expert_memory, (str, Path)):
            # Assume the path points to a serialized ReplayBuffer (e.g., saved as a file)
            try:
                with open(self.expert_memory, "rb") as f:
                    self.expert_memory = pickle.load(f)
                if not isinstance(self.expert_memory, ReplayBuffer):
                    raise ValueError(
                        "Loaded expert memory must be a ReplayBuffer instance"
                    )
            except Exception as e:
                raise ValueError(
                    f"Failed to load expert memory from {self.expert_memory}: {e}"
                )
        elif isinstance(self.expert_memory, dict):
            # Assume the dict contains transitions to populate the ReplayBuffer
            required_keys = [
                "observation",
                "action",
                "reward",
                "next_observation",
                "done",
            ]
            if not all(key in self.expert_memory for key in required_keys):
                raise ValueError(
                    f"Expert memory dict must contain keys: {required_keys}"
                )
            # Populate ReplayBuffer with data from dict
            for i in range(len(self.expert_memory["observation"])):
                self.expert_memory.add(
                    obs=self.expert_memory["observation"][i],
                    action=self.expert_memory["action"][i],
                    reward=self.expert_memory["reward"][i],
                    next_obs=self.expert_memory["next_observation"][i],
                    done=self.expert_memory["done"][i],
                )
        elif not isinstance(self.expert_memory, ReplayBuffer):
            raise ValueError(
                "expert_memory must be a ReplayBuffer, dict, or valid file path"
            )

    def _build_network(self, layers: Sequence[int]) -> nn.Sequential:
        """Helper to build network layers similar to PPO implementation."""
        net = []
        for w1, w2 in zip(layers, layers[1:]):
            net.append(nn.Linear(w1, w2))
            net.append(nn.SiLU())
        net.pop()  # Remove last activation
        return nn.Sequential(*net)

    @torch.jit.export
    def update_normalization(self, observation):
        """Identical to PPO's normalization update."""
        self.num_steps += observation.shape[0] * observation.shape[1]
        input_to_old_mean = observation - self.running_mean
        mean_diff = torch.sum(input_to_old_mean / self.num_steps, dim=(0, 1))
        self.running_mean = self.running_mean + mean_diff
        input_to_new_mean = observation - self.running_mean
        var_diff = torch.sum(input_to_new_mean * input_to_old_mean, dim=(0, 1))
        self.running_variance = self.running_variance + var_diff

        logger.debug(f"{self.running_mean.shape=}")
        logger.debug(f"{self.running_variance.shape=}")

    @torch.jit.export
    def normalize(self, observation: torch.Tensor) -> torch.Tensor:
        """Identical to PPO's normalization."""
        variance = self.running_variance / (self.num_steps + 1.0)
        variance = torch.clip(variance, 1e-6, 1e6)
        logger.debug(observation.shape, self.running_mean.shape, variance.shape)
        return ((observation - self.running_mean) / variance.sqrt()).clip(-5, 5)

    @torch.jit.export
    def _select_action(
        self, observation: torch.Tensor, soft: bool, target: bool
    ) -> torch.Tensor:
        """IBRL-specific action selection with both RL and IL policies."""
        # observation = self.normalize(observation)

        logger.debug(f"_select_action {observation.shape=}")

        batch_size, num_envs, obs_dim = observation.shape

        # Get RL action
        if target:
            rl_action = self.target_rl_policy(observation)
            # Target policy smoothing
            noise = torch.clamp(
                torch.randn_like(rl_action) * self._smooth_noise,
                -self._smooth_clip,
                self._smooth_clip,
            )
            rl_action = torch.clamp(rl_action + noise, -1, 1)
        else:
            rl_action = self.rl_policy(observation)

        # Get IL action
        il_action = self.il_policy.get_action(
            {"observation": observation}
        )  # [1 x num_envs x n_act]

        # Stack actions: shape should be [batch_size, num_envs, 2, action_dim]
        actions = torch.stack([rl_action, il_action], dim=2)
        logger.debug(f"{actions.shape=}")  # Should be [1, 20, 2, 6]

        # Compute Q-values for action selection
        with torch.no_grad():
            # Flatten for critic computation
            observation_flat = observation.view(-1, obs_dim)
            rl_action_flat = rl_action.view(-1, rl_action.shape[-1])
            il_action_flat = il_action.view(-1, il_action.shape[-1])

            logger.debug(f"{rl_action_flat.shape=}")
            logger.debug(f"{il_action_flat.shape=}")

            # Compute Q-values for RL actions
            o_rl_a = torch.cat([observation_flat, rl_action_flat], dim=-1)
            logger.debug(f"{o_rl_a.shape=}")
            q1_rl = self.target_critic1(o_rl_a)
            q2_rl = self.target_critic2(o_rl_a)
            q_rl = torch.min(q1_rl, q2_rl)
            logger.debug(f"{q_rl.shape=}")
            logger.debug(f"{q1_rl.shape=}")
            logger.debug(f"{q2_rl.shape=}")

            # Compute Q-values for IL actions
            o_il_a = torch.cat([observation_flat, il_action_flat], dim=-1)
            q1_il = self.target_critic1(o_il_a)
            q2_il = self.target_critic2(o_il_a)
            q_il = torch.min(q1_il, q2_il)
            logger.debug(f"{q_il.shape=}")
            logger.debug(f"{q1_il.shape=}")
            logger.debug(f"{q2_il.shape=}")
            logger.debug(f"{q_il.shape=}")

            # Reshape back: [batch_size, num_envs, 1]
            q_rl = q_rl.view(batch_size, num_envs, 1)
            q_il = q_il.view(batch_size, num_envs, 1)
            logger.debug(f"{q_rl.shape=}")
            logger.debug(f"{q_il.shape=}")

            # Concatenate: [batch_size, num_envs, 2]
            q_values = torch.cat([q_rl, q_il], dim=-1)
            logger.debug(f"{q_values.shape=}")

        # Soft action selection
        relaxed_q_values = q_values * self._soft_update_beta
        logger.debug(f"{relaxed_q_values.shape=}")  # Should be [1, 20, 2]

        # Select actions based on strategy
        if self.cfg.soft_strategy:
            # Boltzmann exploration
            probs = F.softmax(relaxed_q_values, dim=-1)
            logger.debug(f"{probs.shape=}")  # Should be [1, 20, 2]

            # Sample action type for each environment
            action_idx = torch.multinomial(
                probs.view(-1, 2), 1
            )  # [batch_size * num_envs, 1]
            action_idx = action_idx.view(batch_size, num_envs, 1)  # [1, 20, 1]
            logger.debug(f"{action_idx.shape=}")

            # Use gather to select the appropriate action
            action_idx_expanded = action_idx.unsqueeze(-1).expand(
                -1, -1, -1, actions.shape[-1]
            )
            selected_actions = torch.gather(actions, dim=2, index=action_idx_expanded)
            selected_actions = selected_actions.squeeze(
                2
            )  # Remove the action type dimension

        else:
            # Greedy selection
            action_indices = q_values.argmax(dim=-1, keepdim=True)  # [1, 20, 1]
            action_indices_expanded = action_indices.unsqueeze(-1).expand(
                -1, -1, -1, actions.shape[-1]
            )
            selected_actions = torch.gather(
                actions, dim=2, index=action_indices_expanded
            )
            selected_actions = selected_actions.squeeze(2)

        logger.debug(f"{selected_actions.shape=}")  # Should be [1, 20, 6]

        return selected_actions
        # return {"action": selected_actions.detach()}

    @torch.jit.export
    def get_action(self, input: dict) -> dict:
        """IBRL-specific action selection with both RL and IL policies."""

        observation = input["observation"]
        timestep = input["timestep"]

        # sample random actions, warming up
        if timestep < self._random_timesteps:
            self.il_policy.eval()
            # il_actions, _, _ = self.IL_policy.act({"states": self._state_preprocessor(states)}, role="policy")
            return {"action": self.il_policy(observation)}

        # select actions
        actions = self._select_action(observation, soft=False, target=False)
        # actions, _, _ = self.policy.act({"states": self._state_preprocessor(states)}, role="policy")

        # add exloration noise
        if self._exploration_noise is not None:
            # sample noises

            # noises = self._exploration_noise.sample(actions.shape)

            noises = torch.clamp(
                torch.randn_like(actions) * self._smooth_noise,
                -self._smooth_clip,
                self._smooth_clip,
            )

            # define exploration timesteps
            # this means how many timesteps should it take for the exploration noise to phase out.
            # If no step is defined → decay over the whole training period of self.cfg.num_timesteps
            scale = self._exploration_final_scale
            if self._exploration_timesteps is None:
                self._exploration_timesteps = self.cfg.num_timesteps

            # apply exploration noise
            if timestep <= self._exploration_timesteps:
                scale = (1 - timestep / self._exploration_timesteps) * (
                    self._exploration_initial_scale - self._exploration_final_scale
                ) + self._exploration_final_scale
                noises.mul_(scale)

                # modify actions
                actions.add_(noises)
                # if self._backward_compatibility:
                #     actions = torch.max(
                #         torch.min(actions, self.clip_actions_max), self.clip_actions_min
                #     )
                # else:
                # actions.clamp_(min=self.clip_actions_min, max=self.clip_actions_max)

                # record noises
                # self.track_data(
                #     "Exploration / Exploration noise (max)", torch.max(noises).item()
                # )
                # self.track_data(
                #     "Exploration / Exploration noise (min)", torch.min(noises).item()
                # )
                # self.track_data(
                #     "Exploration / Exploration noise (mean)", torch.mean(noises).item()
                # )

            # else:
            #     # record noises
            #     self.track_data("Exploration / Exploration noise (max)", 0)
            #     self.track_data("Exploration / Exploration noise (min)", 0)
            #     self.track_data("Exploration / Exploration noise (mean)", 0)

        return {"action": actions.detach()}

        # # Stack actions and compute Q-values
        # actions = torch.stack([rl_action, il_action], dim=1)
        # batch_size = actions.size(0)

        # # Compute Q-values for action selection
        # with torch.no_grad():
        #     o_rl_a = torch.cat([observation, rl_action], dim=-1)
        #     q1_rl = self.target_critic1(o_rl_a)
        #     q2_rl = self.target_critic2(o_rl_a)
        #     # q1_rl = self.target_critic1(observation, rl_action)
        #     # q2_rl = self.target_critic2(observation, rl_action)
        #     q_rl = torch.min(q1_rl, q2_rl)

        #     o_il_a = torch.cat([observation, il_action], axis=-1)

        #     q1_il = self.target_critic1(o_il_a)
        #     q2_il = self.target_critic2(o_il_a)
        #     # q1_il = self.target_critic1(observation, il_action)
        #     # q2_il = self.target_critic2(observation, il_action)
        #     q_il = torch.min(q1_il, q2_il)

        #     q_values = torch.cat([q_rl, q_il], dim=-1)

        # # Soft action selection
        # relaxed_q_values = q_values * self.soft_update_beta
        # # probs = F.softmax(relaxed_q_values, dim=2)  # Softmax over action types

        # # # Sample action type for each environment
        # # action_idx = torch.multinomial(probs.view(-1, 2), 1)  # Flatten to [20, 2]
        # # action_idx = action_idx.view(batch_size, num_envs, 1)  # Reshape to [1, 20, 1]
        # # print(
        # #     f"{action_idx.shape=}"
        # # )  # Should be [1, 20, 1] for each env, should we go with rl(0) or il(1)

        # # Select actions based on strategy
        # if self.cfg.soft_strategy:
        #     # Boltzmann exploration
        #     probs = F.softmax(relaxed_q_values, dim=-1)

        #     print(
        #         f"{probs.shape=}"
        #     )  # Should be [1, 20, 2] each env has two q values, one for rl and one for il

        #     # action_indices = probs.multinomial(1).squeeze(1)
        #     # action_idx = torch.multinomial(probs, -1)
        #     action_idx = torch.multinomial(probs.view(-1, 2), 1)  # Flatten to [20, 2]

        #     print(f"{action_idx.shape=}")
        #     print(f"{action_idx=}")
        #     actions = actions[torch.arange(batch_size), action_idx]
        #     # print(action_indices)
        #     # actions = rl_actions * (1 - action_indices) + il_actions * action_indices
        # else:
        #     # Greedy selection
        #     action_indices = q_values.argmax(dim=1)
        #     actions = actions[torch.arange(batch_size), action_indices]
        #     # actions = il_actions

        # print(f"{actions.shape=}")

        # # quit()

        # return {"action": actions}
        # return actions, _, _

        # # Select the appropriate action for each environment
        # # We need to expand action_idx to match the action_dim for gathering
        # action_idx_expanded = action_idx.unsqueeze(-1).expand(
        #     -1, -1, -1, self.action_dim
        # )
        # print(f"{action_idx_expanded.shape=}")  # Should be [1, 20, 1, 6]

        # selected_action = torch.gather(
        #     actions,
        #     dim=2,  # Gather along the action type dimension (dimension 2)
        #     index=action_idx_expanded,
        # ).squeeze(2)  # Remove the action type dimension

        # print(f"{selected_action.shape=}")  # Should be [1, 20, 6]

        # return {"action": selected_action}
        # # Soft action selection

        # print(f"{observation.shape=}")
        # print(f"{rl_action.shape=}")
        # print(f"{il_action.shape=}")
        # print(f"{q_rl.shape=}")
        # print(f"{q_il.shape=}")
        # print(f"{q_values.shape=}")
        # print(f"{batch_size=}")

        # relaxed_q_values = q_values * self.soft_update_beta
        # # print(f"{relaxed_q_values=}")

        # # batch envs val (1x1025x1)
        # relaxed_q_values

        # probs = F.softmax(relaxed_q_values, dim=1)

        # print(f"{probs.shape=}")

        # probs = probs.squeeze(-1)
        # print(f"{probs.shape=}")

        # # action_idx = torch.multinomial(probs, 1)
        # # action_idx = torch.multinomial(probs.view(-1, 2), 1)  # Flatten to [20, 2]

        # # Sample action type for each environment
        # action_idx = torch.multinomial(probs.view(-1, 2), 1)  # Flatten to [20, 2]
        # action_idx = action_idx.view(batch_size, dim_envs, 1)  # Reshape to [1, 20, 1]
        # print(f"{action_idx.shape=}")

        # print(f"{action_idx.shape=}")
        # print(f"{torch.arange(batch_size)=}")
        # print(f"{action_idx.squeeze()=}")
        # # selected_action = actions[torch.arange(batch_size), action_idx.squeeze()]
        # # Select the appropriate action for each environment
        # selected_action = torch.gather(
        #     actions,
        #     dim=2,
        #     index=action_idx.unsqueeze(-1).expand(-1, -1, -1, self.action_dim),
        # ).squeeze(2)  # Remove the action type dimension

        # print(f"{selected_action.shape=}")

        # # quit()

        # return {"action": selected_action}

    @torch.jit.export
    def loss(self, td: Dict[str, torch.Tensor]):
        """IBRL loss computation similar in structure to PPO's loss."""
        observation = self.normalize(td["observation"])
        actions = td["action"]
        rewards = td["reward"] * self.reward_scaling
        next_observation = self.normalize(td["next_observation"])
        dones = td["done"]

        # Critic loss
        with torch.no_grad():
            next_actions = self.get_action(next_observation, target=True)
            no_na = torch.cat([next_observation, next_actions], dim=1)
            target_q1 = self.target_critic1(no_na)
            target_q2 = self.target_critic2(no_na)
            target_q = torch.min(target_q1, target_q2)
            target_values = rewards + (1 - dones) * self._discounting * target_q

        current_q1 = self.critic1(observation, actions)
        current_q2 = self.critic2(observation, actions)
        critic_loss = F.mse_loss(current_q1, target_values) + F.mse_loss(
            current_q2, target_values
        )

        # Delayed policy update
        policy_loss = torch.tensor(0.0, device=self.device)
        if self._critic_update_counter % self._policy_delay == 0:
            # Policy loss
            rl_actions = self.rl_policy(observation)
            actor_q1 = self.critic1(observation, rl_actions)
            policy_loss = -actor_q1.mean()

            # Behavior cloning loss (if expert actions available)
            if "expert_action" in td:
                bc_loss = F.mse_loss(rl_actions, td["expert_action"])
                policy_loss += bc_loss

        self._critic_update_counter += 1

        return critic_loss + policy_loss

    # @torch.jit.export
    # def soft_update(self):
    #     """Soft update target networks similar to using polyak parameter updates."""
    #     with torch.no_grad():
    #         for param, target_param in zip(
    #             self.rl_policy.parameters(), self.target_rl_policy.parameters()
    #         ):
    #             target_param.data.mul_(self._polyak)
    #             target_param.data.add_((1 - self._polyak) * param.data)

    #         for param, target_param in zip(
    #             self.critic1.parameters(), self.target_critic1.parameters()
    #         ):
    #             target_param.data.mul_(self._polyak)
    #             target_param.data.add_((1 - self._polyak) * param.data)

    #         for param, target_param in zip(
    #             self.critic2.parameters(), self.target_critic2.parameters()
    #         ):
    #             target_param.data.mul_(self._polyak)
    #             target_param.data.add_((1 - self._polyak) * param.data)

    @torch.jit.export
    def soft_update(
        self, source_policy: nn.Module, target_policy: nn.Module, polyak: float = 1.0
    ):
        """Soft update target networks using the specified polyak value."""
        with torch.no_grad():
            for source_param, target_param in zip(
                source_policy.parameters(), target_policy.parameters()
            ):
                target_param.data.mul_(polyak)
                target_param.data.add_((1 - polyak) * source_param.data)

    @torch.jit.export
    def update(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.pre_train:
            # extract sampled training data: dict of "observation": torch.Tensor
            td = self.expert_memory.sample(self.cfg.batch_size)
        else:
            # add batch to memory
            self.memory.add_batch(
                {
                    "observation": batch["observation"],
                    "action": batch["action"],
                    "next_observation": batch["next_observation"],
                    "reward": batch["reward"],
                    "done": batch["done"],
                }
            )
            td = self.memory.sample(self.cfg.batch_size)

        metrics = {}

        # when we sample like this we get tensors with dimensions [num_envs, dim].
        # this is not ideal for our structure, so we add a batch dim
        # by unsqueeze
        o, a, r, o2, d = (
            td["observation"].unsqueeze(0),
            td["action"].unsqueeze(0),
            td["reward"].unsqueeze(0).unsqueeze(-1),
            td["next_observation"].unsqueeze(0),
            td["done"].unsqueeze(0).unsqueeze(-1),
        )
        logger.debug(f"{o2.shape=}")

        # gradient steps
        for gradient_step in range(self._gradient_steps):
            # sampled_states = self._state_preprocessor(o, train=not gradient_step)
            # sampled_next_states = self._state_preprocessor(o2)

            with torch.no_grad():
                # select actions
                logger.debug(f"{o2.shape=}")
                a2 = self._select_action(o2, soft=False, target=True)

                no_na = torch.cat([o2, a2], dim=-1)
                logger.debug(f"{no_na.shape=}")
                target_q1 = self.target_critic1(no_na)
                target_q2 = self.target_critic2(no_na)
                target_q = torch.min(target_q1, target_q2)

                # Compute final target values
                # target_qvalues = self._compute_min_q_values(o2, next_actions)
                logger.debug(f"{r.shape=}")
                logger.debug(f"{self._discount_factor=}")
                logger.debug(f"{d.logical_not().shape=}")
                logger.debug(f"{target_q.shape=}")
                target_values = r + self._discount_factor * d.logical_not() * target_q

            # compute critic loss
            oa = torch.cat([o, a], dim=-1)
            critic1_values = self.critic1(oa)
            critic2_values = self.critic2(oa)

            logger.debug(f"{critic1_values.shape=}")
            logger.debug(f"{critic2_values.shape=}")
            logger.debug(f"{target_values.shape=}")
            # quit()

            critic_loss = F.mse_loss(critic1_values, target_values) + F.mse_loss(
                critic2_values, target_values
            )

            # optimization step (critic)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            if self._grad_norm_clip > 0:
                nn.utils.clip_grad_norm_(
                    itertools.chain(
                        self.critic1.parameters(), self.critic2.parameters()
                    ),
                    self._grad_norm_clip,
                )
            self.critic_optimizer.step()

            # delayed update
            self._critic_update_counter += 1
            if not self._critic_update_counter % self._policy_delay:
                # compute policy (actor) loss

                actions: torch.Tensor = self.rl_policy.get_action({"observation": o})[
                    "action"
                ]

                critic_values: torch.Tensor = self.critic1(
                    torch.cat([o, actions], dim=-1)
                )
                if self.pre_train:
                    bc_loss = F.mse_loss(actions, a)
                    # Cheng improvement to add bc_loss
                    policy_loss = -critic_values.mean() + bc_loss
                else:
                    policy_loss = -critic_values.mean()
                    # actions, _, _ = self.policy.act({"states": expert_states}, role="policy")
                    # bc_loss = F.mse_loss(actions, expert_actions)
                    # policy_loss = policy_loss + bc_loss

                # optimization step (policy)
                self.rl_policy_optimizer.zero_grad()

                policy_loss.backward()
                if self._grad_norm_clip > 0:
                    nn.utils.clip_grad_norm_(
                        self.rl_policy.parameters(), self._grad_norm_clip
                    )
                self.rl_policy_optimizer.step()

                self.soft_update(self.target_critic1, self.critic1, self._polyak)

                # update target networks
                # self.target_critic1.update_parameters(
                #     self.critic1,
                #     polyak=self._polyak,
                # )
                self.soft_update(self.target_critic2, self.critic2, self._polyak)
                # self.target_critic_2.update_parameters(
                #     self.critic_2, polyak=self._polyak
                # )
                self.soft_update(self.target_rl_policy, self.rl_policy, self._polyak)
                # self.target_policy.update_parameters(self.policy, polyak=self._polyak)

            # update learning rate
            if self._learning_rate_scheduler:
                self.rl_policy_scheduler.step()
                self.critic_scheduler.step()

            # record data
            if not self._critic_update_counter % self._policy_delay:
                metrics["Loss/Policy loss"] = policy_loss.item()
            metrics["Loss/Critic loss"] = critic_loss.item()

            metrics.update(
                {
                    "Q-network/Q1 (max)": torch.max(critic1_values).item(),
                    "Q-network/Q1 (min)": torch.min(critic1_values).item(),
                    "Q-network/Q1 (mean)": torch.mean(critic1_values).item(),
                    "Q-network/Q2 (max)": torch.max(critic2_values).item(),
                    "Q-network/Q2 (min)": torch.min(critic2_values).item(),
                    "Q-network/Q2 (mean)": torch.mean(critic2_values).item(),
                    "Target/Target (max)": torch.max(target_values).item(),
                    "Target/Target (min)": torch.min(target_values).item(),
                    "Target/Target (mean)": torch.mean(target_values).item(),
                }
            )

            if self._learning_rate_scheduler:
                metrics.update(
                    {
                        "Learning/Policy learning rate": self.rl_policy_scheduler.get_last_lr()[
                            0
                        ],
                        "Learning/Critic learning rate": self.critic_scheduler.get_last_lr()[
                            0
                        ],
                    }
                )

        return metrics

    def save(self, path: Union[str, Path], include_config: bool = True):
        """Save the IBRL agent to a file.

        Args:
            path: Path where to save the model
            include_config: Whether to save configuration separately
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Create checkpoint dictionary
        checkpoint = {
            # Model state dicts
            "rl_policy_state_dict": self.rl_policy.state_dict(),
            "il_policy_state_dict": self.il_policy.state_dict(),
            "critic1_state_dict": self.critic1.state_dict(),
            "critic2_state_dict": self.critic2.state_dict(),
            "target_rl_policy_state_dict": self.target_rl_policy.state_dict(),
            "target_critic1_state_dict": self.target_critic1.state_dict(),
            "target_critic2_state_dict": self.target_critic2.state_dict(),
            # Optimizer state dicts
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "rl_policy_optimizer_state_dict": self.rl_policy_optimizer.state_dict(),
            # Scheduler state dicts
            "rl_policy_scheduler_state_dict": self.rl_policy_scheduler.state_dict()
            if hasattr(self, "rl_policy_scheduler")
            else None,
            "critic_scheduler_state_dict": self.critic_scheduler.state_dict()
            if hasattr(self, "critic_scheduler")
            else None,
            # Normalization parameters
            "num_steps": self.num_steps,
            "running_mean": self.running_mean,
            "running_variance": self.running_variance,
            # Counters and flags
            "_critic_update_counter": self._critic_update_counter,
            "pre_train": self.pre_train,
            # Configuration
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "cfg": dict(self.cfg) if include_config else None,
        }

        # Save main checkpoint
        torch.save(checkpoint, path)
        logger.info(f"IBRL agent saved to {path}")

        # Save configuration separately if requested
        if include_config:
            config_path = path.with_suffix(".config.pt")
            config = {
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "cfg": dict(self.cfg),
            }
            torch.save(config, config_path)
            logger.info(f"Configuration saved to {config_path}")

    def load(self, path: Union[str, Path], strict: bool = True):
        """Load the IBRL agent from a file.

        Args:
            path: Path from where to load the model
            strict: Whether to strictly enforce that the keys in state_dict match the keys returned by this module's state_dict() function
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        # Load checkpoint
        checkpoint = torch.load(path, map_location=self.device)

        # Load model state dicts
        self.rl_policy.load_state_dict(
            checkpoint["rl_policy_state_dict"], strict=strict
        )
        self.il_policy.load_state_dict(
            checkpoint["il_policy_state_dict"], strict=strict
        )
        self.critic1.load_state_dict(checkpoint["critic1_state_dict"], strict=strict)
        self.critic2.load_state_dict(checkpoint["critic2_state_dict"], strict=strict)
        self.target_rl_policy.load_state_dict(
            checkpoint["target_rl_policy_state_dict"], strict=strict
        )
        self.target_critic1.load_state_dict(
            checkpoint["target_critic1_state_dict"], strict=strict
        )
        self.target_critic2.load_state_dict(
            checkpoint["target_critic2_state_dict"], strict=strict
        )

        # Load optimizer states
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
        self.rl_policy_optimizer.load_state_dict(
            checkpoint["rl_policy_optimizer_state_dict"]
        )

        # Load scheduler states if they exist
        if (
            hasattr(self, "rl_policy_scheduler")
            and checkpoint["rl_policy_scheduler_state_dict"] is not None
        ):
            self.rl_policy_scheduler.load_state_dict(
                checkpoint["rl_policy_scheduler_state_dict"]
            )
        if (
            hasattr(self, "critic_scheduler")
            and checkpoint["critic_scheduler_state_dict"] is not None
        ):
            self.critic_scheduler.load_state_dict(
                checkpoint["critic_scheduler_state_dict"]
            )

        # Load normalization parameters
        self.num_steps = checkpoint["num_steps"]
        self.running_mean = checkpoint["running_mean"]
        self.running_variance = checkpoint["running_variance"]

        # Load counters and flags
        self._critic_update_counter = checkpoint["_critic_update_counter"]
        self.pre_train = checkpoint["pre_train"]

        logger.info(f"IBRL agent loaded from {path}")
        return self

    # Also add a convenience method for saving checkpoints during training
    def save_checkpoint(
        self, path: Union[str, Path], epoch: int = None, metrics: dict = None
    ):
        """Save a training checkpoint with additional metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "metrics": metrics,
            "timestamp": torch.tensor(datetime.now().timestamp()),
        }

        # Save the main model
        self.save(path, include_config=False)

        # Save checkpoint metadata
        checkpoint_path = path.with_suffix(".checkpoint.pt")
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Training checkpoint saved to {checkpoint_path}")


if __name__ == "__main__":
    cfg = IBRLCfg(
        env_name="humanoid_running",
        rl_config=TD3Cfg(env_name="humanoid_running"),
        il_config=TD3Cfg(env_name="humanoid_running"),
    )

    envs.register_environment(cfg.env_name, HumanoidRunning)
    env: HumanoidRunning = envs.get_environment(
        cfg.env_name,
        backend=cfg.backend,
    )

    rl_policy = TD3(
        obs_dim=env.observation_size, action_dim=env.action_size, cfg=cfg.rl_config
    )
    il_policy = TD3(
        obs_dim=env.observation_size, action_dim=env.action_size, cfg=cfg.il_config
    )
    ibrl = IBRL(rl_agent=rl_policy, il_agent=il_policy, cfg=cfg)
