import jax
import jax.numpy as jnp
from brax import envs
from brax.envs import Env, PipelineEnv, State
from gymnasium.core import Env as GymEnv
from gymnasium.core import Env as gEnv
from gymnasium.envs.mujoco.half_cheetah_v5 import HalfCheetahEnv
from gymnasium.vector import SyncVectorEnv

from learning.algos.pytorch.ibrl import IBRL

# from learning.algos.pytorch.ppo import PPO
from learning.algos.pytorch.td3 import TD3
from learning.envs.humanoid_running import HumanoidRunning
from utils.cfg import Cfg, IBRLCfg, TD3Cfg
from utils.learning import train

cfg = IBRLCfg(
    env_name="HalfCheetahEnvV5",
    rl_config=TD3Cfg(env_name="HalfCheetahEnvV5"),
    il_config=TD3Cfg(env_name="HalfCheetahEnvV5"),
)


# class GymToBraxEnv(Env):
#     """A batched Brax Env implementation wrapping Gymnasium environments."""

#     def __init__(self, gym_env: GymEnv, cfg: Cfg, backend="cpu"):
#         # Wrap single env in a SyncVectorEnv to make it batched
#         self.gym_env = SyncVectorEnv([lambda: gym_env])
#         self._backend = backend
#         self._dt = getattr(gym_env, "dt", 0.02)

#     @property
#     def observation_size(self):
#         return self.gym_env.single_observation_space.shape[0]

#     @property
#     def action_size(self):
#         return self.gym_env.single_action_space.shape[0]

#     @property
#     def backend(self):
#         return self._backend

#     @property
#     def dt(self) -> float:
#         return self._dt

#     @property
#     def batch_size(self) -> int:
#         return cfg.batch_size

#     def reset(self, rng):
#         obs, _ = self.gym_env.reset()
#         return State(
#             obs=jnp.array(obs),
#             reward=jnp.zeros(self.gym_env.num_envs),
#             done=jnp.zeros(self.gym_env.num_envs, dtype=bool),
#             metrics={},
#         )

#     def step(self, state, action):
#         obs, reward, terminated, truncated, info = self.gym_env.step(action)
#         done = jnp.logical_or(terminated, truncated)
#         return State(
#             obs=jnp.array(obs),
#             reward=jnp.array(reward),
#             done=jnp.array(done),
#             metrics=info,
#         )


# build gymnasium environment
# gym_env = HalfCheetahEnv()
# brax_env = GymToBraxEnv(gym_env, cfg)
envs.register_environment(cfg.env_name, HumanoidRunning)
brax_env = HumanoidRunning = envs.get_environment(cfg.env_name)


rl_policy = TD3(
    obs_dim=brax_env.observation_size,
    action_dim=brax_env.action_size,
    cfg=cfg.rl_config,
)
il_policy = TD3(
    obs_dim=brax_env.observation_size,
    action_dim=brax_env.action_size,
    cfg=cfg.il_config,
)
ibrl = IBRL(rl_policy=rl_policy, il_policy=il_policy, cfg=cfg)


def progress_cb(total_steps, progress):
    print(total_steps, progress)


train(ibrl, brax_env, cfg, progress_cb=progress_cb)
