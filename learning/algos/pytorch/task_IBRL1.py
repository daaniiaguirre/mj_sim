import isaacgym
import isaacgymenvs

import torch
import torch.nn as nn
import gym, gymnasium
import copy
import itertools
import numpy as np
import torch.nn.functional as F

# from algorithms.IBRL_active import IBRL
from algorithms.IBRL import IBRL
# Import the skrl components to build the RL system
from skrl.models.torch import Model, GaussianMixin, DeterministicMixin
from skrl.memories.torch import RandomMemory
from skrl.agents.torch.ddpg import DDPG, DDPG_DEFAULT_CONFIG
from skrl.agents.torch.td3 import TD3, TD3_DEFAULT_CONFIG
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.noises.torch import GaussianNoise, OrnsteinUhlenbeckNoise
from skrl.trainers.torch import SequentialTrainer
from skrl.envs.torch import wrap_env
from skrl.envs.torch import load_isaacgym_env_preview4
from skrl.utils import set_seed
from skrl.utils import postprocessing

# set the seed for reproducibility
set_seed(21)

# Define the NN architecture (stochastic and deterministic models) for the agents using mixins.
# - StochasticActor: takes as input the environment's observation/state and returns an action
# - DeterministicActor: takes as input the environment's observation/state and returns an action
# - Critic: takes the state and action as input and provides a value to guide the policy
class ILActor(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False, dropout_rate=0.0):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.net = nn.Sequential(nn.Linear(self.num_observations, 64),
                                 nn.Dropout(dropout_rate),
                                 # nn.ReLU(),
                                 nn.ELU(),
                                 nn.Linear(64, 32),
                                 nn.Dropout(dropout_rate),
                                 # nn.ReLU(),
                                 nn.ELU(),
                                 nn.Linear(32, self.num_actions))

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}


# Bayesian Linear Layer using Bayes by Backprop
class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(BayesianLinear, self).__init__()
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features).normal_(0, 0.1))
        self.weight_log_var = nn.Parameter(torch.Tensor(out_features, in_features).normal_(-3, 0.1))
        self.bias_mu = nn.Parameter(torch.Tensor(out_features).normal_(0, 0.1))
        self.bias_log_var = nn.Parameter(torch.Tensor(out_features).normal_(-3, 0.1))

    def forward(self, x):
        weight_std = torch.exp(0.5 * self.weight_log_var)
        bias_std = torch.exp(0.5 * self.bias_log_var)
        weight_eps = torch.randn_like(weight_std)
        bias_eps = torch.randn_like(bias_std)
        weight = self.weight_mu + weight_std * weight_eps
        bias = self.bias_mu + bias_std * bias_eps
        return torch.addmm(bias, x, weight.t())

    def kl_divergence(self):
        kl_weight = -0.5 * torch.sum(1 + self.weight_log_var - self.weight_mu.pow(2) - self.weight_log_var.exp())
        kl_bias = -0.5 * torch.sum(1 + self.bias_log_var - self.bias_mu.pow(2) - self.bias_log_var.exp())
        return kl_weight + kl_bias

# Bayesian Neural Network for Behavior Cloning
class BayesianBC(nn.Module):
    def __init__(self, observation_space, action_space, device, clip_actions=True, dropout_rate=0.3):
        super(BayesianBC, self).__init__()
        self.device = device
        self.num_observations = observation_space.shape[0]
        self.num_actions = action_space.shape[0]

        self.fc1 = BayesianLinear(self.num_observations, 64)
        self.fc2 = BayesianLinear(64, 32)
        self.output_layer = BayesianLinear(32, self.num_actions)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, inputs):
        x = F.relu(self.fc1(inputs))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.output_layer(x), {}

    def kl_divergence(self):
        return self.fc1.kl_divergence() + self.fc2.kl_divergence() + self.output_layer.kl_divergence()

    def predict_with_uncertainty(self, state, n_samples=20):
        self.eval()
        predictions = torch.stack([self.forward(state)[0] for _ in range(n_samples)])
        mean_prediction = predictions.mean(dim=0)
        uncertainty = predictions.var(dim=0)
        return mean_prediction, uncertainty

class DeterministicActor(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False, dropout_rate=0.3):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.net = nn.Sequential(nn.Linear(self.num_observations, 64),
                                 nn.Dropout(dropout_rate),
                                 # nn.ReLU(),
                                 nn.ELU(),
                                 nn.Linear(64, 32),
                                 nn.Dropout(dropout_rate),
                                 # nn.ReLU(),
                                 nn.ELU(),
                                 nn.Linear(32, self.num_actions))

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}

class Critic(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False, dropout_rate=0.3):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions)

        self.net = nn.Sequential(nn.Linear(self.num_observations + self.num_actions, 64),
                                 nn.Dropout(dropout_rate),
                                 # nn.ReLU(),
                                 nn.ELU(),
                                 nn.Linear(64, 32),
                                 nn.Dropout(dropout_rate),
                                 # nn.ReLU(),
                                 nn.ELU(),
                                 nn.Linear(32, 1))

    def compute(self, inputs, role):
        return self.net(torch.cat([inputs["states"], inputs["taken_actions"]], dim=1)), {}


# Load and wrap the Isaac Gym environment
env = isaacgymenvs.make(seed=0,
                        task="Cartpole",
                        num_envs=1,
                        sim_device="cuda:0",
                        rl_device="cuda:0",
                        graphics_device_id=0,
                        headless=True)
env = wrap_env(env)

device = env.device


# Instantiate a RandomMemory (without replacement) as shared experience replay memory
memory = RandomMemory(memory_size=10000, num_envs=env.num_envs, device=device, replacement=True)
expert_memory = RandomMemory(memory_size=1000, num_envs=env.num_envs, device=device, replacement=False)

# Behavior clone (BC) requires 1 model to learn the expert behavior, directly load
models_BC = {}
models_BC["policy"] = ILActor(env.observation_space, env.action_space, device, clip_actions=True)
# Load the full saved state
saved_state = torch.load("./runs/BC_cart_1000demo/checkpoints/agent_2000.pt")
# Extract just the policy weights
policy_state = saved_state["policy"]
models_BC["policy"].load_state_dict(policy_state)
models_BC["policy"].eval()

# # # # Behavior clone (BC) BNN
# model_BNN = BayesianBC(env.observation_space, env.action_space, device)
# model_BNN.load_state_dict(torch.load('BNN2.pt'))
# model_BNN.eval()
# # # instantiate the agent's models, Behavior clone (BC) requires 1 model to learn the expert behavior
# models_BC = {}
# models_BC["policy"] = model_BNN

# TD3 requires 6 models, visit its documentation for more details
# https://skrl.readthedocs.io/en/latest/modules/skrl.agents.td3.html#spaces-and-models
models_td3 = {}
models_td3["policy"] = DeterministicActor(env.observation_space, env.action_space, device, clip_actions=True)
models_td3["target_policy"] = DeterministicActor(env.observation_space, env.action_space, device, clip_actions=True)
models_td3["critic_1"] = Critic(env.observation_space, env.action_space, device)
models_td3["critic_2"] = Critic(env.observation_space, env.action_space, device)
models_td3["target_critic_1"] = Critic(env.observation_space, env.action_space, device)
models_td3["target_critic_2"] = Critic(env.observation_space, env.action_space, device)

# Initialize the models' parameters (weights and biases) using a Gaussian distribution
for model in models_td3.values():
    model.init_parameters(method_name="normal_", mean=0.0, std=0.1)

# Configure and instantiate the agent.
# https://skrl.readthedocs.io/en/latest/modules/skrl.agents.td3.html#configuration-and-hyperparameters
cfg_td3 = TD3_DEFAULT_CONFIG.copy()
cfg_td3["exploration"]["noise"] = GaussianNoise(0, 0.1, device=device)
cfg_td3["smooth_regularization_noise"] = GaussianNoise(0, 0.1, device=device)
cfg_td3["smooth_regularization_clip"] = 0.1
cfg_td3["gradient_steps"] = 1
cfg_td3["batch_size"] = 128
cfg_td3["random_timesteps"] = 0
cfg_td3["learning_starts"] = 0 #30000
cfg_td3["learning_rate"] = 3e-4
# logging to TensorBoard and write checkpoints each 25 and 1000 timesteps respectively
cfg_td3["experiment"]["write_interval"] = 50
cfg_td3["experiment"]["checkpoint_interval"] = 200

agent_IBRL = IBRL(models=models_td3,
                models_il=models_BC,
                memory=memory,
                expert_memory=expert_memory,
                cfg=cfg_td3,
                observation_space=env.observation_space,
                action_space=env.action_space,
                device=device)


# Configure and instantiate the RL trainer
cfg = {"timesteps": 10000, "headless": False}
trainer = SequentialTrainer(cfg=cfg,
                            env=env,
                            agents=agent_IBRL)

# start training
trainer.train()

# # Evaluate policy
# # load checkpoint (agent)
# # agent_IBRL.load("./runs/IBRL1/checkpoints/agent_30000.pt")
# # agent_IBRL.load("./runs/IBRLe/checkpoints/agent_100000.pt")
# agent_IBRL.load("./runs/IBRLnewbnn/checkpoints/agent_90000.pt")
# # Configure and instantiate the RL trainer
# cfg = {"timesteps": 4000, "headless": False}
# trainer = SequentialTrainer(cfg=cfg,
#                             env=env,
#                             agents=agent_IBRL,
#                             agents_scope=[])
# # evaluate the agent
# trainer.eval()
