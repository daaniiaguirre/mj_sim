import copy
import os
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from ml_collections.config_dict import ConfigDict

from learning.algos.utils.replay_buffer import ReplayBuffer
from utils.cfg import Cfg, TD3Cfg

TD3_DEFAULT_CONFIG = ConfigDict(
    {
        "unroll_length": 10,
        "num_minibatches": 24,
        "num_evals": 5,
        "num_timesteps": 30_000_000,
        "num_envs": 1024,
        "seed": 0,
        "max_replay_size": 1_000_000,
        "policy_hidden_layer_sizes": [256, 256],
        "value_hidden_layer_sizes": [256, 256],
        "noise_clip": 0.5,
        "policy_noise": 0.2,
        "discounting": 0.97,  # discounting factor, also known as gamma
        "device": "cuda",  # the device on which the computations are made
        "gradient_steps": 1,  # gradient steps
        "batch_size": 64,  # training batch size
        "discount_factor": 0.99,  # discount factor (gamma)
        "polyak": 0.005,  # soft update hyperparameter (tau)
        "actor_learning_rate": 1e-3,  # actor learning rate
        "critic_learning_rate": 1e-3,  # critic learning rate
        "learning_rate_scheduler": None,  # learning rate scheduler class (see torch.optim.lr_scheduler)
        "learning_rate_scheduler_kwargs": {},  # learning rate scheduler's kwargs (e.g. {"step_size": 1e-3})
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
        "smooth_regularization_clip": 0.5,  # clip for smooth regularization
        "rewards_shaper": None,  # rewards shaping function: Callable(reward, timestep, timesteps) -> reward
        "mixed_precision": False,  # enable automatic mixed precision for higher performance
        "experiment": {
            "directory": "",  # experiment's parent directory
            "experiment_name": "",  # experiment name
            "write_interval": "auto",  # TensorBoard writing interval (timesteps)
            "checkpoint_interval": "auto",  # interval for checkpoints (timesteps)
            "store_separately": False,  # whether to store checkpoints separately
            "wandb": False,  # whether to use Weights & Biases
            "wandb_kwargs": {},  # wandb kwargs (see https://docs.wandb.ai/ref/python/init)
        },
    }
)


class TD3(nn.Module):
    """
    Twin Delayed Deep Deterministic Policy Gradient (TD3) implementation.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        cfg: ConfigDict,
    ):
        super(TD3, self).__init__()

        self.cfg = cfg

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        # self.hidden_sizes = cfg.policy_hidden_layer_sizes
        self.device = cfg.device
        self.gamma = cfg.discounting
        self.polyak = cfg.polyak
        self.policy_noise = cfg.policy_noise
        self.noise_clip = cfg.noise_clip
        self.policy_delay = cfg.policy_delay

        # Actor network
        self.actor = self._build_network(
            obs_dim,
            action_dim,
            cfg.policy_hidden_layer_sizes,
            output_activation=nn.Tanh(),
        )
        self.actor_target = copy.deepcopy(self.actor)

        # Twin critics
        self.critic1 = self._build_network(
            obs_dim + action_dim, 1, cfg.value_hidden_layer_sizes
        )
        self.critic2 = self._build_network(
            obs_dim + action_dim, 1, cfg.value_hidden_layer_sizes
        )
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=cfg.actor_learning_rate
        )
        self.critic1_optimizer = torch.optim.Adam(
            self.critic1.parameters(), lr=cfg.critic_learning_rate
        )
        self.critic2_optimizer = torch.optim.Adam(
            self.critic2.parameters(), lr=cfg.critic_learning_rate
        )

        # Freeze target networks
        for param in self.actor_target.parameters():
            param.requires_grad = False
        for param in self.critic1_target.parameters():
            param.requires_grad = False
        for param in self.critic2_target.parameters():
            param.requires_grad = False

        self.to(self.device)
        self.total_it = 0

        self.memory = ReplayBuffer(self.cfg.max_replay_size, device=self.cfg.device)

    @torch.jit.export
    def _build_network(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Tuple[int, ...],
        output_activation: nn.Module = None,
    ) -> nn.Sequential:
        layers = []
        prev_size = input_dim
        for size in hidden_sizes:
            layers.append(nn.Linear(prev_size, size))
            layers.append(nn.ReLU())
            prev_size = size
        layers.append(nn.Linear(prev_size, output_dim))
        if output_activation is not None:
            layers.append(output_activation)
        return nn.Sequential(*layers)

    @torch.jit.export
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass for actor network."""
        return self.actor(obs)

    @torch.jit.export
    def get_action(
        self, input: dict, deterministic: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Get action from policy with optional exploration noise."""

        obs = input["observation"]

        with torch.no_grad():
            action = self.actor(obs)
            if not deterministic:
                action += torch.randn_like(action) * self.policy_noise
                action = torch.clamp(action, -1.0, 1.0)
            return {"action": action}

    @torch.jit.export
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Update TD3 networks using a batch of transitions.

        we expect batch to be
        {
            "observation": torch observation.shape =  [6, 1024, 27]
        }

        """
        # Add the new batch to the replay buffer
        self.memory.add_batch(
            {
                "observation": batch["observation"],
                "action": batch["action"],
                "next_observation": batch["next_observation"],
                "reward": batch["reward"],
                "done": batch["done"],
            }
        )

        # Flatten the time and batch dimensions together

        # Sample from replay buffer (use current batch if buffer isn't ready)

        # if self.replay_buffer.is_ready(self.cfg.batch_size):
        train_batch = self.memory.sample(self.cfg.batch_size)
        # else:
        #     train_batch = batch  # Fall back to current batch if buffer is empty
        obs = train_batch["observation"].reshape(
            -1, self.obs_dim
        )  # [unroll*batch, obs]
        actions = train_batch["action"].reshape(-1, self.action_dim)
        next_obs = train_batch["next_observation"].reshape(-1, self.obs_dim)
        rewards = train_batch["reward"].reshape(-1)  # [unroll*batch]
        dones = train_batch["done"].reshape(-1)

        # obs = batch["observation"]
        # actions = batch["action"]
        # next_obs = batch["next_observation"]
        # rewards = batch["reward"]
        # dones = batch["done"]

        self.total_it += 1

        # print("in update")
        # print(f"\t{obs.shape=}")
        # print(f"\t{next_obs.shape=}")
        # print(f"\t{actions.shape=}")
        # print(f"\t{rewards.shape=}")
        # print(f"\t{dones.shape=}")

        # quit()

        # print(" ----- we started updating -----")

        with torch.no_grad():
            # Target policy smoothing
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = (self.actor_target(next_obs) + noise).clamp(-1.0, 1.0)

            # Compute target Q values
            # print(f"{next_obs.shape=}", f"{next_actions.shape=}")

            # target_q1 = self.critic1_target(torch.cat([next_obs, next_actions], dim=2))
            # target_q2 = self.critic2_target(torch.cat([next_obs, next_actions], dim=2))

            no_na = torch.cat([next_obs, next_actions], dim=-1)
            # print(f"{no_na.shape=}")  # next obs + next act should be 10x2048x(5+1)

            target_q1 = self.critic1_target(no_na)
            target_q2 = self.critic2_target(no_na)
            # target_q1 = self.critic1_target(no_na).squeeze()
            # target_q2 = self.critic2_target(no_na).squeeze()

            # these should be 10x2048
            # print(f"{target_q1.shape=}")
            # print(f"{target_q2.shape=}")
            target_q = torch.squeeze(torch.min(target_q1, target_q2))

            # print(f"{rewards.shape=}")
            # print(f"{dones.shape=}")
            # print(f"{self.gamma=}")
            # print(f"{target_q.shape=}")
            target_q = rewards + (1 - dones) * self.gamma * target_q
            # print(f"{target_q.shape=}")

        # Update critics
        # print(f"\t{obs.shape=}")
        # print(f"\t{actions.shape=}")
        # current_q1 = torch.squeeze(self.critic1(torch.cat([obs, actions], dim=2)))
        # current_q2 = torch.squeeze(self.critic2(torch.cat([obs, actions], dim=2)))

        oa = torch.cat([obs, actions], dim=1)
        # oa = torch.cat([obs, actions], dim=-1)

        # print(f"\t{oa.shape=}")  # this should be 10x2048x6

        # -----------------

        current_q1 = self.critic1(oa).squeeze()
        current_q2 = self.critic2(oa).squeeze()
        # current_q1 = self.critic1(torch.cat([obs, actions], dim=-1)).squeeze()
        # current_q2 = self.critic2(torch.cat([obs, actions], dim=-1)).squeeze()

        # print("loss 1")
        # print(f"\t{current_q1.shape=}")
        # print(f"\t{current_q2.shape=}")
        # print(f"\t{target_q.shape=}")

        # print(f"{current_q1.shape=}", f"{target_q.shape=}")
        # current_q1 = self.critic1(torch.cat([obs, actions], dim=1))
        # current_q2 = self.critic2(torch.cat([obs, actions], dim=1))
        # print(f"{current_q1.shape=}")
        # print(f"{target_q.shape=}")
        # both should be 10x2048
        critic1_loss = F.mse_loss(current_q1, target_q)
        critic2_loss = F.mse_loss(current_q2, target_q)

        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()

        # Delayed policy updates
        actor_loss = None
        if self.total_it % self.policy_delay == 0:
            # Update actor
            actor_loss = -self.critic1(torch.cat([obs, self.actor(obs)], dim=-1)).mean()
            # actor_loss = -self.critic1(torch.cat([obs, self.actor(obs)], dim=2)).mean()
            # actor_loss = -self.critic1(torch.cat([obs, self.actor(obs)], dim=1)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Update target networks
            self._soft_update(self.actor_target, self.actor)
            self._soft_update(self.critic1_target, self.critic1)
            self._soft_update(self.critic2_target, self.critic2)

        return {
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "actor_loss": actor_loss.item() if actor_loss is not None else 0.0,
        }

    @torch.jit.export
    def _soft_update(self, target: nn.Module, source: nn.Module):
        """Soft update target network parameters."""
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                self.polyak * source_param.data
                + (1.0 - self.polyak) * target_param.data
            )

    def save(self, path: str, filename: str = "td3_checkpoint.pth") -> None:
        """Save the model and optimizer states to a file.

        Args:
            path: Directory where to save the model
            filename: Name of the checkpoint file
        """
        # Create directory if it doesn't exist
        Path(path).mkdir(parents=True, exist_ok=True)
        save_path = os.path.join(path, filename)

        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic1_state_dict": self.critic1.state_dict(),
                "critic2_state_dict": self.critic2.state_dict(),
                "actor_target_state_dict": self.actor_target.state_dict(),
                "critic1_target_state_dict": self.critic1_target.state_dict(),
                "critic2_target_state_dict": self.critic2_target.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic1_optimizer_state_dict": self.critic1_optimizer.state_dict(),
                "critic2_optimizer_state_dict": self.critic2_optimizer.state_dict(),
                "total_it": self.total_it,
            },
            save_path,
        )

        print(f"Model saved to {save_path}")

    def load(self, path: str, filename: str = "td3_checkpoint.pth") -> None:
        """Load the model and optimizer states from a file.

        Args:
            path: Directory where the model is saved
            filename: Name of the checkpoint file
        """
        load_path = os.path.join(path, filename)

        if not os.path.exists(load_path):
            raise FileNotFoundError(f"No checkpoint found at {load_path}")

        checkpoint = torch.load(load_path, map_location=self.device)

        # Load network states
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic1.load_state_dict(checkpoint["critic1_state_dict"])
        self.critic2.load_state_dict(checkpoint["critic2_state_dict"])
        self.actor_target.load_state_dict(checkpoint["actor_target_state_dict"])
        self.critic1_target.load_state_dict(checkpoint["critic1_target_state_dict"])
        self.critic2_target.load_state_dict(checkpoint["critic2_target_state_dict"])

        # Load optimizer states
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.critic1_optimizer.load_state_dict(
            checkpoint["critic1_optimizer_state_dict"]
        )
        self.critic2_optimizer.load_state_dict(
            checkpoint["critic2_optimizer_state_dict"]
        )

        # Load training iteration count
        self.total_it = checkpoint["total_it"]

        print(f"Model loaded from {load_path}")
