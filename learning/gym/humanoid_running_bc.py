import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import tyro
from brax import envs
from skrl.envs.torch import load_isaacgym_env_preview4, wrap_env
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.noises.torch import GaussianNoise, OrnsteinUhlenbeckNoise
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import postprocessing, set_seed
from tqdm import tqdm

# from learning.algos.pytorch.BC import BC, BC_DEFAULT_CONFIG
from learning.algos.pytorch.bc import BC, BC_DEFAULT_CONFIG
from learning.envs.humanoid_running import HumanoidRunning
from utils.args import Args

# set the seed for reproducibility
set_seed(21)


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

        self.net = nn.Sequential(
            nn.Linear(self.num_observations, 64),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.Dropout(dropout_rate),
            nn.ELU(),
            nn.Linear(32, self.num_actions),
        )

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}


@dataclass(frozen=True)
class HumanoidRunningPytorchArgs(Args):
    env_name: str = Path(__file__).parent.parent
    num_evals: int = 20
    batch_size: int = 128
    # num_envs: int = 50
    num_minibatches: int = 32
    eval_frequency: int = 10_000
    # eval_frequency: int = Args.num_timesteps // num_evals
    memory_size: int = 10_000
    # memory_size: int = 100_000
    expert_data_path: str = "humanoid_running_single_sim_dataset.npz"  # Path to expert data  # Path to expert data
    num_timesteps: int = 1_000_000


args = tyro.cli(HumanoidRunningPytorchArgs, description=__doc__)

backend = "mjx"

# Load and wrap the environment
envs.register_environment(args.env_name, HumanoidRunning)
env: HumanoidRunning = envs.get_environment(args.env_name)
env = envs.create(
    args.env_name,
    batch_size=args.num_envs,
    episode_length=args.episode_length,
    backend=backend,
)
env = wrap_env(env)
device = env.device

# Instantiate the BC model
models_BC = {}
models_BC["policy"] = BCmodel(
    env.observation_space, env.action_space, device, clip_actions=True, dropout_rate=0.3
)

# BC configuration
cfg_BC = BC_DEFAULT_CONFIG.copy()
cfg_BC["gradient_steps"] = 1
cfg_BC["batch_size"] = args.batch_size
cfg_BC["exploration"]["noise"] = GaussianNoise(0, 0.0001, device=device)
cfg_BC["smooth_regularization_clip"] = 0.1
cfg_BC["experiment"]["write_interval"] = 50
cfg_BC["experiment"]["checkpoint_interval"] = 1000

# Initialize model parameters
for model in models_BC.values():
    model.init_parameters(method_name="normal_", mean=0.0, std=0.1)


# Initialize BC agent with no memory
agent_BC = BC(
    models=models_BC,
    memory=None,  # Initialize with no memory
    cfg=cfg_BC,
    observation_space=env.observation_space,
    action_space=env.action_space,
    device=device,
)

if not os.path.exists(args.expert_data_path):
    raise FileNotFoundError(f"Expert data not found at {args.expert_data_path}")

print(f"Loading expert data from {args.expert_data_path}")
# Load data into memory
expert_data = np.load(args.expert_data_path)

n_transitions = -1

n_expert_transitions = len(expert_data["states"][:n_transitions])

# Create memory buffer
expert_memory = RandomMemory(
    memory_size=n_expert_transitions,
    device=device,
    replacement=False,
)

agent_BC.load_memory(expert_memory)

# Add samples to memory
for i in tqdm(range(n_expert_transitions)):
    agent_BC.expert_memory.add_samples(
        states=torch.tensor(
            expert_data["states"][i], dtype=torch.float32, device=device
        ),
        actions=torch.tensor(
            expert_data["actions"][i], dtype=torch.float32, device=device
        ),
        rewards=torch.tensor(
            expert_data["rewards"][i], dtype=torch.float32, device=device
        ),
        next_states=torch.tensor(
            expert_data["next_states"][i], dtype=torch.float32, device=device
        ),
        terminated=torch.tensor(
            # expert_data["dones"][i],
            # device=device,
            expert_data["dones"][i],
            # dtype=torch.int64,
            device=device,
        ),
    )

# for label in ["states", "actions", "rewards", "next_states"]:
#     T = agent_BC.expert_memory.get_tensor_by_name(label)
#     print(torch.isnan(T).any())
#     assert not torch.isnan(T).any()


# sys.exit()

# Configure and instantiate the RL trainer
cfg = BC_DEFAULT_CONFIG.copy()
cfg["headless"] = True
cfg["timesteps"] = 10_000
# cfg = {
#     "directory": "/home/vims/git/mj_sim/learning/tmp/",  # experiment's parent directory
#     "experiment_name": "experiment_name",  # experiment name
#     "timesteps": args.num_timesteps,
#     "headless": True,
#     "eval_frequency": args.eval_frequency,
#     "eval_steps": args.episode_length * args.num_envs,
#     "checkpoint_interval": 10_000,
#     "experiment": {
#         "checkpoint_interval": 10_000,
#     },
# }

# cfg_td3 = TD3_DEFAULT_CONFIG.copy()
# cfg_td3["exploration"]["noise"] = GaussianNoise(0, 0.1, device=device)
# cfg_td3["smooth_regularization_noise"] = GaussianNoise(0, 0.1, device=device)
# cfg_td3["smooth_regularization_clip"] = 0.1
# cfg_td3["gradient_steps"] = 1
# cfg_td3["batch_size"] = 256  # 512
# cfg_td3["random_timesteps"] = 0
# cfg_td3["learning_starts"] = 5000  # 30000
# logging to TensorBoard and write checkpoints each 25 and 1000 timesteps respectively
cfg["experiment"]["write_interval"] = 50
cfg["experiment"]["checkpoint_interval"] = 1000

trainer = SequentialTrainer(cfg=cfg, env=env, agents=agent_BC)

print("training bc...")
# Start training
trainer.train()
