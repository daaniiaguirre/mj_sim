import copy
import math
from dataclasses import dataclass, field
from typing import Dict, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from brax import envs
from torch import optim

# from learning.algos.pytorch.ppo import PPO
from learning.algos.pytorch.td3 import TD3
from learning.envs.humanoid_running import HumanoidRunning
from utils.cfg import Cfg, PPOCfg, TD3Cfg


class IBRLAgent(nn.Module):
    """IBRL Agent with similar structure to PPO but with IBRL-specific components."""

    def __init__(self, rl_policy: nn.Module, il_policy: nn.Module, cfg: IBRLCfg):
        super(IBRLAgent, self).__init__()

        self.rl_policy = rl_policy
        self.il_policy = il_policy
        self.cfg = cfg

        # Value networks (twin critics)
        self.critic1 = self._build_network(self.cfg.value_hidden_layer_sizes + [1])
        self.critic2 = self._build_network(self.cfg.value_hidden_layer_sizes + [1])

        # Target networks
        self.target_rl_policy = copy.deepcopy(self.rl_policy)
        self.target_critic1 = copy.deepcopy(self.critic1)
        self.target_critic2 = copy.deepcopy(self.critic2)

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
            cfg.policy_hidden_layer_sizes[0], device=self.device
        )

        self.soft_update_beta = self.cfg.soft_update_beta
        self.policy_delay = self.cfg.policy_delay
        self.smooth_noise = self.cfg.smooth_noise
        self.smooth_clip = self.cfg.smooth_clip
        self.polyak = self.cfg.polyak

        # Hyperparameters
        self.entropy_cost = cfg.entropy_cost
        self.discounting = cfg.discounting
        self.reward_scaling = cfg.reward_scaling
        self.device = cfg.device

        # Counters
        self.critic_update_counter = 0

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

    @torch.jit.export
    def normalize(self, observation):
        """Identical to PPO's normalization."""
        variance = self.running_variance / (self.num_steps + 1.0)
        variance = torch.clip(variance, 1e-6, 1e6)
        return ((observation - self.running_mean) / variance.sqrt()).clip(-5, 5)

    @torch.jit.export
    def get_action(self, observation: torch.Tensor, target: bool = False):
        """IBRL-specific action selection with both RL and IL policies."""
        observation = self.normalize(observation)

        # Get RL action
        if target:
            rl_action = self.target_rl_policy(observation)
            # Target policy smoothing
            noise = torch.clamp(
                torch.randn_like(rl_action) * self.smooth_noise,
                -self.smooth_clip,
                self.smooth_clip,
            )
            rl_action = torch.clamp(rl_action + noise, -1, 1)
        else:
            rl_action = self.rl_policy(observation)

        # Get IL action
        il_action = self.il_policy(observation)

        # Stack actions and compute Q-values
        actions = torch.stack([rl_action, il_action], dim=1)
        batch_size = actions.size(0)

        # Compute Q-values for action selection
        with torch.no_grad():
            q1_rl = self.target_critic1(observation, rl_action)
            q2_rl = self.target_critic2(observation, rl_action)
            q_rl = torch.min(q1_rl, q2_rl)

            q1_il = self.target_critic1(observation, il_action)
            q2_il = self.target_critic2(observation, il_action)
            q_il = torch.min(q1_il, q2_il)

            q_values = torch.cat([q_rl, q_il], dim=1)

        # Soft action selection
        probs = F.softmax(q_values * self.soft_update_beta, dim=1)
        action_idx = torch.multinomial(probs, 1)
        selected_action = actions[torch.arange(batch_size), action_idx.squeeze()]

        return selected_action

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
            target_q1 = self.target_critic1(next_observation, next_actions)
            target_q2 = self.target_critic2(next_observation, next_actions)
            target_q = torch.min(target_q1, target_q2)
            target_values = rewards + (1 - dones) * self.discounting * target_q

        current_q1 = self.critic1(observation, actions)
        current_q2 = self.critic2(observation, actions)
        critic_loss = F.mse_loss(current_q1, target_values) + F.mse_loss(
            current_q2, target_values
        )

        # Delayed policy update
        policy_loss = torch.tensor(0.0, device=self.device)
        if self.critic_update_counter % self.policy_delay == 0:
            # Policy loss
            rl_actions = self.rl_policy(observation)
            actor_q1 = self.critic1(observation, rl_actions)
            policy_loss = -actor_q1.mean()

            # Behavior cloning loss (if expert actions available)
            if "expert_action" in td:
                bc_loss = F.mse_loss(rl_actions, td["expert_action"])
                policy_loss += bc_loss

        self.critic_update_counter += 1

        return critic_loss + policy_loss

    @torch.jit.export
    def soft_update(self):
        """Soft update target networks similar to PPO's parameter updates."""
        with torch.no_grad():
            for param, target_param in zip(
                self.rl_policy.parameters(), self.target_rl_policy.parameters()
            ):
                target_param.data.mul_(self.polyak)
                target_param.data.add_((1 - self.polyak) * param.data)

            for param, target_param in zip(
                self.critic1.parameters(), self.target_critic1.parameters()
            ):
                target_param.data.mul_(self.polyak)
                target_param.data.add_((1 - self.polyak) * param.data)

            for param, target_param in zip(
                self.critic2.parameters(), self.target_critic2.parameters()
            ):
                target_param.data.mul_(self.polyak)
                target_param.data.add_((1 - self.polyak) * param.data)


if __name__ == "__main__":
    # env =

    # il_policy = DiffusionPolicy()

    @dataclass
    class IBRLCfg(Cfg):
        rl_config: Union[TD3Cfg, PPOCfg]
        il_config: Union[TD3Cfg, PPOCfg]
        soft_update_beta: float = 0.2
        policy_delay: int = 2
        smooth_noise: float = 0.1
        smooth_clip: float = 0.1
        polyak: float = 0.005

    @dataclass
    class TestCfg(IBRLCfg):
        env_name: str = "humanoid_running"

        rl_config: TD3Cfg = field(default_factory=TD3Cfg)
        il_config: TD3Cfg = field(default_factory=TD3Cfg)

    args = tyro.cli(TestCfg, description=__doc__)

    envs.register_environment(args.env_name, HumanoidRunning)
    env: HumanoidRunning = envs.get_environment(
        args.env_name,
        backend=args.backend,
    )

    cfg_ibrl = IBRLCfg()
    cfg_td3 = TD3Cfg()

    rl_policy = TD3(cfg=cfg_td3)
    il_policy = TD3(cfg=cfg_td3)
    ibrl = IBRLAgent(rl_policy=rl_policy, il_policy=il_policy, cfg=cfg_ibrl)
