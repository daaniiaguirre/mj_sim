import time
from pathlib import Path

import jax
import mujoco as mj
import mujoco.viewer
import numpy as np
import torch
from brax import envs
from skrl.envs.torch import load_isaacgym_env_preview4, wrap_env

from learning.algos.pytorch.bc import BC
from learning.envs.humanoid_running import HumanoidRunning

_LEARNING = Path(__file__).parent.parent
_MODEL_PATH = _LEARNING / "pytorch_models" / "humanoid_policy.pt"

# Initialize device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Register environment
envs.register_environment("humanoid", HumanoidRunning)
# env = envs.get_environment("humanoid")
env = envs.create(
    "humanoid",
    # batch_size=args.num_envs,
    # episode_length=args.episode_length,
    # backend=backend,
)
env = wrap_env(env)
# Get Mujoco model
mj_model: mj.MjModel = env.sys.mj_model
mj_data = mj.MjData(mj_model)


def get_obs(data: mj.MjData) -> np.ndarray:
    """Observes humanoid body position, velocities, and angles."""
    position = data.qpos.copy()
    position = position[2:]  # Remove first two elements

    # Convert Mujoco data to numpy array
    obs = np.concatenate(
        [
            position,
            data.qvel,
            data.cinert[1:].ravel(),
            data.cvel[1:].ravel(),
            data.qfrc_actuator,
        ]
    )
    return obs.astype(np.float32)


def load_bc_model(model_path: Path, device: torch.device) -> BC:
    """Load a trained BC model"""
    # First create a dummy BC instance with the right architecture
    # (You'll need to specify your model architecture here)
    from skrl.models.torch import DeterministicMixin, Model

    from learning.algos.pytorch.bc import BC_DEFAULT_CONFIG

    class BCPolicy(DeterministicMixin, Model):
        def __init__(self, observation_space, action_space, device):
            Model.__init__(self, observation_space, action_space, device)
            DeterministicMixin.__init__(self, clip_actions=True)

            self.net = torch.nn.Sequential(
                torch.nn.Linear(observation_space, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, action_space),
                torch.nn.Tanh(),
            )

        def compute(self, inputs, role):
            return self.net(inputs["states"]), {}

    # Create dummy models dictionary
    models = {
        "policy": BCPolicy(
            observation_space=env.observation_space.shape[0],
            action_space=env.action_space.shape[0],
            device=device,
        )
    }

    # Create BC agent with dummy config
    agent = BC(
        models=models,
        observation_space=env.observation_space.shape,
        action_space=env.action_space.shape,
        device=device,
        cfg=BC_DEFAULT_CONFIG,
    )

    # Load the actual trained weights
    agent.load(model_path)
    agent.eval()
    return agent


# Load the BC policy
policy = load_bc_model(_MODEL_PATH, device)

jit_step = jax.jit(mj.mj_step)

with mujoco.viewer.launch_passive(
    model=mj_model,
    data=mj_data,
    show_left_ui=False,
    show_right_ui=False,
) as viewer:
    while viewer.is_running():
        step_start = time.time()

        # Get observation
        obs = get_obs(mj_data)

        # Convert to PyTorch tensor and add batch dimension
        obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)

        # Get action from policy - BC agent uses act() method
        with torch.no_grad():
            actions, _, _ = policy.act({"states": obs_tensor}, role="policy")

        # Convert action to numpy and remove batch dimension
        action = actions.squeeze(0).cpu().numpy()

        # Apply control
        mj_data.ctrl = action

        # Step simulation
        jit_step(mj_model, mj_data)
        # mj.mj_step(mj_model, mj_data)

        # Sync viewer
        viewer.sync()

        # Rudimentary time keeping
        time_until_next_step = mj_model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
