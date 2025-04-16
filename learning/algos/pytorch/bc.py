import copy
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import gym
import gymnasium
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from brax import envs
from skrl.agents.torch.td3 import TD3, TD3_DEFAULT_CONFIG
from skrl.envs.torch import load_isaacgym_env_preview4, wrap_env
from skrl.memories.torch import Memory, RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.noises.torch import GaussianNoise, OrnsteinUhlenbeckNoise
from skrl.trainers.torch import ParallelTrainer, SequentialTrainer
from skrl.utils import postprocessing, set_seed
from tqdm import tqdm

from learning.algos.pytorch.base import Agent

# from learning.algos.pytorch.BC import BC, BC_DEFAULT_CONFIG
from learning.envs.humanoid_running import HumanoidRunning
from utils.args import Args
from utils.learning import is_memory_bank_valid

BC_DEFAULT_CONFIG = {
    "gradient_steps": 1,
    "batch_size": 256,
    "discount_factor": 0.99,
    "polyak": 0.005,
    "actor_learning_rate": 1e-3,
    "learning_rate_scheduler": None,
    "learning_rate_scheduler_kwargs": {},
    "state_preprocessor": None,
    "state_preprocessor_kwargs": {},
    "random_timesteps": 0,
    "learning_starts": 0,
    "grad_norm_clip": 0,
    "exploration": {
        "noise": None,
        "initial_scale": 0.1,
        "final_scale": 1e-3,
        "timesteps": None,
    },
    "smooth_regularization_noise": None,
    "smooth_regularization_clip": 0.1,
    "rewards_shaper": None,
    "experiment": {
        "directory": "",
        "experiment_name": "",
        "write_interval": 50,
        "checkpoint_interval": 100,
        "store_separately": False,
        "wandb": False,
        "wandb_kwargs": {},
    },
}


class BC(Agent):
    def __init__(
        self,
        models: Dict[str, Model],
        memory: Optional[Union[Memory, Tuple[Memory]]] = None,
        observation_space: Optional[
            Union[int, Tuple[int], gym.Space, gymnasium.Space]
        ] = None,
        action_space: Optional[
            Union[int, Tuple[int], gym.Space, gymnasium.Space]
        ] = None,
        device: Optional[Union[str, torch.device]] = None,
        cfg: Optional[dict] = None,
        early_stopping_patience: int = 10,
    ) -> None:
        """Behavior Clone (BC)

        Modified to initialize with no memory by default and load memory later
        """
        _cfg = copy.deepcopy(BC_DEFAULT_CONFIG)
        _cfg.update(cfg if cfg is not None else {})
        super().__init__(
            models=models,
            memory=memory,
            observation_space=observation_space,
            action_space=action_space,
            device=device,
            cfg=_cfg,
        )

        # Initialize with no expert memory
        self.expert_memory = None
        self._tensors_names = [
            "states",
            "actions",
            "rewards",
            "next_states",
            "terminated",
        ]

        # models
        self.policy = self.models.get("policy", None)
        self.checkpoint_modules["policy"] = self.policy

        # configuration
        self._gradient_steps = self.cfg["gradient_steps"]
        self._batch_size = self.cfg["batch_size"]
        self._discount_factor = self.cfg["discount_factor"]
        self._polyak = self.cfg["polyak"]
        self._actor_learning_rate = self.cfg["actor_learning_rate"]
        self._learning_rate_scheduler = self.cfg["learning_rate_scheduler"]
        self._state_preprocessor = self.cfg["state_preprocessor"]
        self._exploration_noise = self.cfg["exploration"]["noise"]
        self._exploration_initial_scale = self.cfg["exploration"]["initial_scale"]
        self._exploration_final_scale = self.cfg["exploration"]["final_scale"]
        self._exploration_timesteps = self.cfg["exploration"]["timesteps"]
        self._rewards_shaper = self.cfg["rewards_shaper"]
        self._smooth_regularization_noise = self.cfg["smooth_regularization_noise"]
        self._smooth_regularization_clip = self.cfg["smooth_regularization_clip"]
        self._grad_norm_clip = self.cfg["grad_norm_clip"]

        # set up optimizers and learning rate schedulers
        if self.policy is not None:
            self.policy_optimizer = torch.optim.Adam(
                self.policy.parameters(), lr=self._actor_learning_rate
            )
            if self._learning_rate_scheduler is not None:
                self.policy_scheduler = self._learning_rate_scheduler(
                    self.policy_optimizer, **self.cfg["learning_rate_scheduler_kwargs"]
                )
            self.checkpoint_modules["policy_optimizer"] = self.policy_optimizer

        # set up preprocessors
        if self._state_preprocessor:
            self._state_preprocessor = self._state_preprocessor(
                **self.cfg["state_preprocessor_kwargs"]
            )
            self.checkpoint_modules["state_preprocessor"] = self._state_preprocessor
        else:
            self._state_preprocessor = self._empty_preprocessor

        self.validation_interval = cfg["validation_interval"]  # Add this
        self.validation_ratio = cfg["validation_ratio"]
        self.best_validation_loss = float("inf")
        self.early_stopping_patience = early_stopping_patience

    def init(self, trainer_cfg: Optional[Dict[str, Any]] = None) -> None:
        """Initialize the agent"""
        super().init(trainer_cfg=trainer_cfg)
        self.set_mode("eval")

    def _split_train_val(self):
        """Split expert memory into training and validation sets"""
        if not hasattr(self, "_train_memory") or not hasattr(self, "_val_memory"):
            # Split only once
            total_samples = len(self.expert_memory.get_tensor_by_name("states"))
            val_size = int(total_samples * self.validation_ratio)

            self._train_memory = RandomMemory(memory_size=total_samples - val_size)
            self._val_memory = RandomMemory(memory_size=val_size)

            # Create tensors in both memories
            for mem in [self._train_memory, self._val_memory]:
                mem.create_tensor(
                    name="states", size=self.observation_space, dtype=torch.float32
                )
                mem.create_tensor(
                    name="next_states", size=self.observation_space, dtype=torch.float32
                )
                mem.create_tensor(
                    name="actions", size=self.action_space, dtype=torch.float32
                )
                mem.create_tensor(name="rewards", size=1, dtype=torch.float32)
                mem.create_tensor(name="terminated", size=1, dtype=torch.bool)

            # Split the data
            all_indices = np.arange(total_samples)
            np.random.shuffle(all_indices)
            val_indices = all_indices[:val_size]
            train_indices = all_indices[val_size:]

            # Populate memories
            for i in train_indices:
                self._train_memory.add_samples(
                    states=self.expert_memory.get_tensor_by_name("states")[i]
                    .clone()
                    .detach(),
                    # states=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("states")[i],
                    #     dtype=torch.float32,
                    # ),
                    actions=self.expert_memory.get_tensor_by_name("actions")[i]
                    .clone()
                    .detach(),
                    # actions=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("actions")[i],
                    #     dtype=torch.float32,
                    # ),
                    rewards=self.expert_memory.get_tensor_by_name("rewards")[i]
                    .clone()
                    .detach(),
                    # rewards=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("rewards")[i],
                    #     dtype=torch.float32,
                    # ),
                    next_states=self.expert_memory.get_tensor_by_name("next_states")[i]
                    .clone()
                    .detach(),
                    # next_states=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("next_states")[i],
                    #     dtype=torch.float32,
                    # ),
                    terminated=self.expert_memory.get_tensor_by_name("terminated")[i]
                    .clone()
                    .detach(),
                    # terminated=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("terminated")[i],
                    #     dtype=torch.bool,
                    # ),
                )

            for i in val_indices:
                self._val_memory.add_samples(
                    states=self.expert_memory.get_tensor_by_name("states")[i]
                    .clone()
                    .detach(),
                    # states=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("states")[i],
                    #     dtype=torch.float32,
                    # ),
                    actions=self.expert_memory.get_tensor_by_name("actions")[i]
                    .clone()
                    .detach(),
                    # actions=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("actions")[i],
                    #     dtype=torch.float32,
                    # ),
                    rewards=self.expert_memory.get_tensor_by_name("rewards")[i]
                    .clone()
                    .detach(),
                    # rewards=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("rewards")[i],
                    #     dtype=torch.float32,
                    # ),
                    next_states=self.expert_memory.get_tensor_by_name("next_states")[i]
                    .clone()
                    .detach(),
                    # next_states=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("next_states")[i],
                    #     dtype=torch.float32,
                    # ),
                    terminated=self.expert_memory.get_tensor_by_name("terminated")[i]
                    .clone()
                    .detach(),
                    # terminated=torch.tensor(
                    #     self.expert_memory.get_tensor_by_name("terminated")[i],
                    #     dtype=torch.bool,
                    # ),
                )

    def load_memory(self, memory: Memory) -> None:
        """Load a memory buffer into the agent
        Args:
            memory: Pre-populated memory buffer to load
        """

        self.expert_memory = memory
        self.expert_memory.create_tensor(
            name="states", size=self.observation_space, dtype=torch.float32
        )
        self.expert_memory.create_tensor(
            name="next_states", size=self.observation_space, dtype=torch.float32
        )
        self.expert_memory.create_tensor(
            name="actions", size=self.action_space, dtype=torch.float32
        )
        self.expert_memory.create_tensor(name="rewards", size=1, dtype=torch.float32)
        self.expert_memory.create_tensor(name="terminated", size=1, dtype=torch.bool)
        print("Loading in memory...")
        for i in tqdm(range(len(memory["states"]))):
            self.expert_memory.add_samples(
                states=torch.tensor(
                    memory["states"][i], dtype=torch.float32, device=self.device
                ),
                actions=torch.tensor(
                    memory["actions"][i], dtype=torch.float32, device=self.device
                ),
                rewards=torch.tensor(
                    memory["rewards"][i], dtype=torch.float32, device=self.device
                ),
                next_states=torch.tensor(
                    memory["next_states"][i], dtype=torch.float32, device=self.device
                ),
                terminated=torch.tensor(
                    # expert_data["dones"][i],
                    # device=device,
                    memory["dones"][i],
                    # dtype=torch.int64,
                    device=self.device,
                ),
            )

    def load_memory_from_file(
        self, path: Union[str, Path], format: str = "npz"
    ) -> None:
        """Load memory from a file
        Args:
            path: Path to memory file
            format: File format ('npz', 'pt', etc.)
        """
        if format == "npz":
            if not is_memory_bank_valid(path):
                return

            data = np.load(path)

            memory = RandomMemory(memory_size=len(data["states"]))
            memory.create_tensor(
                name="states", size=self.observation_space.shape[0], dtype=torch.float32
            )
            memory.create_tensor(
                name="next_states",
                size=self.observation_space.shape[0],
                dtype=torch.float32,
            )
            memory.create_tensor(
                name="actions", size=self.action_space.shape[0], dtype=torch.float32
            )
            memory.create_tensor(name="rewards", size=1, dtype=torch.float32)
            memory.create_tensor(name="terminated", size=1, dtype=torch.bool)

            # Assuming data contains keys matching our tensor names
            for i in tqdm(range(len(data["states"]))):
                memory.add_samples(
                    states=torch.tensor(data["states"][i], dtype=torch.float32),
                    actions=torch.tensor(data["actions"][i], dtype=torch.float32),
                    rewards=torch.tensor(data["rewards"][i], dtype=torch.float32),
                    next_states=torch.tensor(
                        data["next_states"][i], dtype=torch.float32
                    ),
                    terminated=torch.tensor(data["dones"][i]),
                    # terminated=torch.tensor(data["dones"][i], dtype=torch.bool),
                )

            self.expert_memory = memory
        else:
            raise ValueError(f"Unsupported memory format: {format}")

    def load_memory_from_array(self, data: Dict[str, np.ndarray]) -> None:
        """Load memory from numpy arrays
        Args:
            data: Dictionary containing numpy arrays with keys:
                  - 'states'
                  - 'actions'
                  - 'rewards'
                  - 'next_states'
                  - 'dones'
        """
        memory = RandomMemory()
        memory.create_tensor(
            name="states", size=self.observation_space, dtype=torch.float32
        )
        memory.create_tensor(
            name="next_states", size=self.observation_space, dtype=torch.float32
        )
        memory.create_tensor(
            name="actions", size=self.action_space, dtype=torch.float32
        )
        memory.create_tensor(name="rewards", size=1, dtype=torch.float32)
        memory.create_tensor(name="terminated", size=1, dtype=torch.bool)

        for i in range(len(data["states"])):
            memory.add_samples(
                states=torch.tensor(data["states"][i], dtype=torch.float32),
                actions=torch.tensor(data["actions"][i], dtype=torch.float32),
                rewards=torch.tensor(data["rewards"][i], dtype=torch.float32),
                next_states=torch.tensor(data["next_states"][i], dtype=torch.float32),
                terminated=torch.tensor(data["dones"][i], dtype=torch.bool),
            )

        self.expert_memory = memory

    def act(self, states: torch.Tensor, timestep: int, timesteps: int) -> torch.Tensor:
        """Process the environment's states to make a decision (actions) using the main policy

        :param states: Environment's states
        :type states: torch.Tensor
        :param timestep: Current timestep
        :type timestep: int
        :param timesteps: Number of timesteps
        :type timesteps: int

        :return: Actions
        :rtype: torch.Tensor
        """
        # sample deterministic actions
        actions, _, _ = self.policy.act(
            {"states": self._state_preprocessor(states)}, role="policy"
        )

        # BNN
        # actions, _, _ = self.policy({"states": self._state_preprocessor(states)}, role="policy")

        # if not self.training:
        #     # Sample expert buffer
        #     sampled_states, sampled_actions, sampled_rewards, sampled_next_states, sampled_dones = \
        #         self.expert_memory.sample(names=self._tensors_names, batch_size=self._batch_size)[0]
        #
        #     # gradient steps
        #     sampled_states = self._state_preprocessor(sampled_states)
        #     # print('sampled_states', sampled_states)
        #
        #     # sample noises
        #     noises = self._exploration_noise.sample(sampled_states.shape)
        #     sampled_states.add_(noises)
        #
        #     # Compute actor loss
        #     actions, _, _ = self.policy.act({"states": sampled_states}, role="policy")
        #     bc_loss = F.mse_loss(actions, sampled_actions)
        #     self.track_data("Loss / Policy loss", bc_loss.item())
        # else:
        # add exloration noise
        if self._exploration_noise is not None:
            # sample noises
            noises = self._exploration_noise.sample(actions.shape)

            # define exploration timesteps
            scale = self._exploration_final_scale
            if self._exploration_timesteps is None:
                self._exploration_timesteps = timesteps

            # apply exploration noise
            if timestep <= self._exploration_timesteps:
                scale = (1 - timestep / self._exploration_timesteps) * (
                    self._exploration_initial_scale - self._exploration_final_scale
                ) + self._exploration_final_scale
                noises.mul_(scale)

                # modify actions
                actions.add_(noises)

                # record noises
                self.track_data(
                    "Exploration / Exploration noise (max)", torch.max(noises).item()
                )
                self.track_data(
                    "Exploration / Exploration noise (min)", torch.min(noises).item()
                )
                self.track_data(
                    "Exploration / Exploration noise (mean)", torch.mean(noises).item()
                )

            else:
                # record noises
                self.track_data("Exploration / Exploration noise (max)", 0)
                self.track_data("Exploration / Exploration noise (min)", 0)
                self.track_data("Exploration / Exploration noise (mean)", 0)

        return actions, None, None

    def record_transition(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        infos: Any,
        timestep: int,
        timesteps: int,
    ) -> None:
        """Record an environment transition in memory

        :param states: Observations/states of the environment used to make the decision
        :type states: torch.Tensor
        :param actions: Actions taken by the agent
        :type actions: torch.Tensor
        :param rewards: Instant rewards achieved by the current actions
        :type rewards: torch.Tensor
        :param next_states: Next observations/states of the environment
        :type next_states: torch.Tensor
        :param terminated: Signals to indicate that episodes have terminated
        :type terminated: torch.Tensor
        :param truncated: Signals to indicate that episodes have been truncated
        :type truncated: torch.Tensor
        :param infos: Additional information about the environment
        :type infos: Any type supported by the environment
        :param timestep: Current timestep
        :type timestep: int
        :param timesteps: Number of timesteps
        :type timesteps: int
        """
        super().record_transition(
            states,
            actions,
            rewards,
            next_states,
            terminated,
            truncated,
            infos,
            timestep,
            timesteps,
        )
        # storage transition in memory
        self.expert_memory.add_samples(
            states=states,
            actions=actions,
            rewards=rewards,
            next_states=next_states,
            terminated=terminated,
            truncated=truncated,
        )
        # self.eval_memory.save("/home/chen/Downloads/new", "pt")
        # if timestep == timesteps - 1:
        #     self.expert_memory.save("/home/chen/Downloads/new/eval", "csv")
        # pass

    def pre_interaction(self, timestep: int, timesteps: int) -> None:
        """Callback called before the interaction with the environment

        :param timestep: Current timestep
        :type timestep: int
        :param timesteps: Number of timesteps
        :type timesteps: int
        """
        pass

    def post_interaction(self, timestep: int, timesteps: int) -> None:
        """Callback called after the interaction with the environment

        :param timestep: Current timestep
        :type timestep: int
        :param timesteps: Number of timesteps
        :type timesteps: int
        """
        self.set_mode("train")
        self._update(timestep, timesteps)
        self.set_mode("eval")

        # write tracking data and checkpoints
        super().post_interaction(timestep, timesteps)

    def _update(self, timestep: int, timesteps: int) -> None:
        """Algorithm's main update step
        :param timestep: Current timestep
        :type timestep: int
        :param timesteps: Number of timesteps
        :type timesteps: int
        """
        # Sample expert buffer
        (
            sampled_states,
            sampled_actions,
            sampled_rewards,
            sampled_next_states,
            sampled_dones,
        ) = self.expert_memory.sample(
            names=self._tensors_names, batch_size=self._batch_size
        )[0]

        # gradient steps
        for gradient_step in range(self._gradient_steps):
            # print('sampled_states', sampled_states)
            sampled_states = self._state_preprocessor(
                sampled_states, train=not gradient_step
            )
            # print('sampled_states', sampled_states)

            # sample noises
            noises = self._exploration_noise.sample(sampled_states.shape)
            sampled_states.add_(noises)

            # Compute actor loss
            actions, _, _ = self.policy.act({"states": sampled_states}, role="policy")
            bc_loss = F.mse_loss(actions, sampled_actions)
            # print('actions', actions)
            # print('sampled_actions', sampled_actions)

            # optimization step (policy)
            self.policy_optimizer.zero_grad()
            bc_loss.backward()
            if self._grad_norm_clip > 0:
                nn.utils.clip_grad_norm_(self.policy.parameters(), self._grad_norm_clip)
            self.policy_optimizer.step()

            # update target networks
            self.policy.update_parameters(self.policy, polyak=self._polyak)

            # update learning rate.
            if self._learning_rate_scheduler:
                self.policy_scheduler.step()

            self.track_data("Loss / Policy loss", bc_loss.item())

            if self._learning_rate_scheduler:
                self.track_data(
                    "Learning / Policy learning rate",
                    self.policy_scheduler.get_last_lr()[0],
                )

        # In your _update method, add these tracking calls:
        self.track_data("Train / Loss", bc_loss.item())
        self.track_data(
            "Train / Learning Rate", self.policy_optimizer.param_groups[0]["lr"]
        )

        # Add validation
        if timestep % self.validation_interval == 0:
            val_loss = self._validate(timestep)
            self.track_data("Validation / Loss", val_loss)

    def _validate(self, timestep: int) -> float:
        """Run validation on the validation set"""
        self._split_train_val()
        self.policy.eval()

        val_loss = 0
        num_batches = 0

        # Sample all validation data (or use mini-batches for large datasets)
        val_states, val_actions, _, _, _ = self._val_memory.sample(
            names=self._tensors_names, batch_size=len(self._val_memory)
        )[0]

        with torch.no_grad():
            pred_actions, _, _ = self.policy.act(
                {"states": self._state_preprocessor(val_states)}, role="policy"
            )
            val_loss = F.mse_loss(pred_actions, val_actions).item()

        self.track_data("Validation / Loss", val_loss)

        # Track best model
        if val_loss < self.best_validation_loss:
            self.best_validation_loss = val_loss
            self.no_improvement_count = 0
            self.track_data("Validation / Best Loss", val_loss)
        else:
            self.no_improvement_count += 1

        if self.no_improvement_count >= self.early_stopping_patience:
            print(f"Early stopping at timestep {timestep}...")
            self.training = False  # This will stop the training loop

        self.policy.train()
        return val_loss


class BCmodel(DeterministicMixin, Model):
    def __init__(
        self,
        observation_space,
        action_space,
        device,
        clip_actions=False,
        dropout_rate=0.3,
    ):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        # self.net = nn.Sequential(
        #     nn.Linear(self.num_observations, 2),
        #     nn.Dropout(dropout_rate),
        #     nn.ELU(),
        #     # nn.Linear(3, 4),
        #     # nn.Dropout(dropout_rate),
        #     # nn.ELU(),
        #     nn.Linear(2, self.num_actions),
        # )
        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 3),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(3, 4),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(4, self.num_actions),
        )
        # self.net = nn.Sequential(
        #     nn.Linear(self.num_observations, 64),
        #     nn.Dropout(dropout_rate),
        #     nn.ELU(),
        #     nn.Linear(64, 32),
        #     nn.Dropout(dropout_rate),
        #     nn.ELU(),
        #     nn.Linear(32, self.num_actions),
        # )

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}
