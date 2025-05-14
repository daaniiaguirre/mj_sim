import json
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
from brax import envs
from skrl.envs.torch import load_isaacgym_env_preview4, wrap_env
from skrl.models.torch import DeterministicMixin, Model

from learning.algos.pytorch.bc import BC, BC_DEFAULT_CONFIG, BCmodel
from learning.envs.inverted_pendulum import InvertedPendulum

_LEARNING = Path(__file__).parent.parent
_MODEL_PATH = (
    _LEARNING / "../runs/25-04-11_08-37-53-993994_BC/checkpoints/best_agent.pt"
    # _LEARNING / "../runs/25-04-10_17-21-48-285755_BC/checkpoints/best_agent.pt"
    # _LEARNING / "data/bc/25-04-10_15-00-20-597907_BC/checkpoints/best_agent.pt"
)

# Initialize device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Register environment
envs.register_environment("inverted_pendulum", InvertedPendulum)
# env = envs.get_environment("humanoid")
mj_env: InvertedPendulum = envs.create("inverted_pendulum", batch_size=256)
env = wrap_env(mj_env)
# Get Mujoco model
mj_model: mj.MjModel = mj_env.sys.mj_model
mj_data = mj.MjData(mj_model)


o = mj_env._get_obs(mj_data, np.array([0]))

print(o)


def load_bc_model(model_path: Path, device: torch.device) -> BC:
    """Load a trained BC model"""
    # First create a dummy BC instance with the right architecture

    # Instantiate the BC model
    models_BC = {}
    models_BC["policy"] = BCmodel(env.observation_space, env.action_space, device)

    # Create BC agent with dummy config
    agent = BC(
        models=models_BC,
        observation_space=mj_env._observation_size,
        # observation_space=env.observation_space.shape,
        action_space=mj_env._action_size,
        # action_space=env.action_space.shape,
        device=device,
        cfg=BC_DEFAULT_CONFIG,
    )

    # Load the actual trained weights
    agent.load(model_path)
    # agent.eval()
    return agent


# Load the BC policy
policy = load_bc_model(_MODEL_PATH, device)

i = 0
q = []
t = []

mj_data.joint(0).qpos = np.deg2rad(30)

while True:
    # with mujoco.viewer.launch_passive(
    #     model=mj_model,
    #     data=mj_data,
    #     show_left_ui=False,
    #     show_right_ui=False,
    # ) as viewer:
    #     while viewer.is_running():
    step_start = time.time()

    # Get observation
    obs = mj_env._get_obs(mj_data, np.array([0]))

    # Convert to PyTorch tensor and add batch dimension
    obs_tensor = torch.from_numpy(np.array(obs)).unsqueeze(0).to(device)

    # Get action from policy - BC agent uses act() method
    with torch.no_grad():
        actions, _, _ = policy.act(obs_tensor, timestep=i, timesteps=1000)
        print(actions)
        # actions, _, _ = policy.act({"states": obs_tensor}, timestep=i, timesteps=i)
        # actions, _, _ = policy.act({"states": obs_tensor}, role="policy")

    # Convert action to numpy and remove batch dimension
    action = actions.squeeze(0).cpu().numpy()

    # Apply control
    mj_data.ctrl = action

    # Step simulation
    mj.mj_step(mj_model, mj_data)

    print(f"{np.rad2deg(mj_data.joint(0).qpos)}")

    q.append(mj_data.qpos[0])
    t.append(mj_data.time)

    if i > 1000:
        # if i % 1000 == 0:
        break
        mj_data.joint(0).qpos = np.random.uniform(-1, 1)
    if i > 10_000:
        break
    i += 1
    # print(i, 10_000)

with open("tmp/test.json", "w") as f:
    json.dump({"q": q, "t": t}, f, indent=4)
print("done")
