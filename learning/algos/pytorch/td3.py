import copy
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.cfg import Cfg, TD3Cfg


class TD3(nn.Module):
    """
    Twin Delayed Deep Deterministic Policy Gradient (TD3) implementation.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        cfg: TD3Cfg,
        # hidden_sizes: Tuple[int, ...] = (256, 256),
        # device: str = "cpu",
        # actor_lr: float = 3e-4,
        # critic_lr: float = 3e-4,
        # gamma: float = 0.99,
        # tau: float = 0.005,
        # policy_noise: float = 0.2,
        # noise_clip: float = 0.5,
        # policy_delay: int = 2,
    ):
        super(TD3, self).__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        # self.hidden_sizes = cfg.policy_hidden_layer_sizes
        self.device = cfg.device
        self.gamma = cfg.discounting
        self.tau = cfg.tau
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
            self.actor.parameters(), lr=cfg.actor_lr
        )
        self.critic1_optimizer = torch.optim.Adam(
            self.critic1.parameters(), lr=cfg.critic_lr
        )
        self.critic2_optimizer = torch.optim.Adam(
            self.critic2.parameters(), lr=cfg.critic_lr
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

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass for actor network."""
        return self.actor(obs)

    def get_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> torch.Tensor:
        """Get action from policy with optional exploration noise."""
        with torch.no_grad():
            action = self.actor(obs)
            if not deterministic:
                action += torch.randn_like(action) * self.policy_noise
                action = torch.clamp(action, -1.0, 1.0)
            return action

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Update TD3 networks using a batch of transitions."""
        obs = batch["observation"]
        actions = batch["action"]
        next_obs = batch["next_observation"]
        rewards = batch["reward"]
        dones = batch["done"]

        self.total_it += 1

        with torch.no_grad():
            # Target policy smoothing
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = (self.actor_target(next_obs) + noise).clamp(-1.0, 1.0)

            # Compute target Q values
            target_q1 = self.critic1_target(torch.cat([next_obs, next_actions], dim=1))
            target_q2 = self.critic2_target(torch.cat([next_obs, next_actions], dim=1))
            target_q = torch.min(target_q1, target_q2)
            target_q = rewards + (1 - dones) * self.gamma * target_q

        # Update critics
        current_q1 = self.critic1(torch.cat([obs, actions], dim=1))
        current_q2 = self.critic2(torch.cat([obs, actions], dim=1))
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
            actor_loss = -self.critic1(torch.cat([obs, self.actor(obs)], dim=1)).mean()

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

    def _soft_update(self, target: nn.Module, source: nn.Module):
        """Soft update target network parameters."""
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                self.tau * source_param.data + (1.0 - self.tau) * target_param.data
            )
