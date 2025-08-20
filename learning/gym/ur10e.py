import functools
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import jax
import tyro
from brax import envs
from brax.envs import Env, PipelineEnv, State
from brax.io import model
from brax.training.agents.ppo import train as ppo
from flax.training import orbax_utils
from matplotlib import pyplot as plt
from ml_collections import ConfigDict
from mujoco_playground import registry, wrapper
from orbax import checkpoint as ocp

import wandb
from learning.algos.pytorch.td3 import TD3
from learning.envs.ur10e import UR10e
from learning.gym.playground2 import Trainer
from learning.gym.playground3 import TrainerMJX
from utils.cfg import Cfg, TD3Cfg
from utils.learning import create_data_directory


@dataclass
class UR10eArgs(Cfg):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = "ur10e"
    # env_name: str = Path(__file__).stem

    """Algorithm to use for training."""

    num_evals: int = 100

    num_envs: int = 500

    batch_size: int = 50
    num_minibatches: int = 10


cfg = tyro.cli(UR10eArgs, description=__doc__)

# session = wandb.init(
#     # set the wandb project where this run will be logged
#     project=args.env_name,
#     # track hyperparameters and run metadata
#     config=args,
# )

# save path init
# session_path = create_data_directory(
#     environment_name=args.env_name, session_name=session.name
# )


print("..............................")

# register enfironment
envs.register_environment(cfg.env_name, UR10e)
env: PipelineEnv = envs.get_environment(cfg.env_name)


# env = envs.create(
#     cfg.env_name,
#     batch_size=cfg.num_envs,
#     episode_length=cfg.episode_length,
#     backend=cfg.backend,
# )

# env = wrapper.wrap_for_brax_training(env)

# env: UR10e = envs.get_environment(args.env_name)

# define the jit reset/step functions
# jit_reset = jax.jit(env.reset)
# jit_step = jax.jit(env.step)

# check_point_eval_env: UR10e = envs.get_environment(args.env_name)


# def checkpoint_callback(current_step: int, make_inference_fn: Callable, params: tuple):
#     """
#     A user-defined callback function that can be used for saving
#     policy checkpoints
#     """
#     running_stats, policy_net, value_net = params[0], params[1], params[2]

#     # running_stats, policy_net, value_net = params[0], params[1].policy, params[1].value

#     # env: UR10e = envs.get_environment(args.env_name)

#     cp_frames = env.get_demo_video(
#         make_inference_fn=make_inference_fn,
#         params=(running_stats, policy_net),
#         eval_env=check_point_eval_env,
#     )

#     # wandb.log(
#     #     {f"{session.name} demo: step {current_step}": wandb.Video(cp_frames, fps=60)},
#     #     step=current_step,
#     # )
#     # save checkpoints
#     orbax_checkpointer = ocp.PyTreeCheckpointer()
#     save_args = orbax_utils.save_args_from_target(params)
#     # path = session_path / "checkpoints" / f"{current_step}"
#     # orbax_checkpointer.save(path, params, force=True, save_args=save_args)


def evaluation_callback(num_steps: int, metrics: dict):
    """
    A user-defined callback function for reporting/plotting metrics
    """
    times.append(datetime.now())
    wandb.log(metrics)


def config_override(cfg: TD3Cfg):
    cfg.seed = 0
    # cfg.num_timesteps = 2_000_000
    # cfg.num_evals = 20
    cfg.reward_scaling = 1
    cfg.episode_length = 1000
    cfg.normalize_observations = True
    cfg.discounting = 0.97
    cfg.learning_rate = 3e-4
    # cfg.adam_eps = 1e-5
    # cfg.num_envs = 128
    # cfg.num_eval_envs = 128
    # cfg.batch_size = 64
    cfg.grad_updates_per_step = 50
    cfg.alpha = 2.5
    cfg.max_replay_size = 1_000_000
    # cfg.min_replay_size = 8192
    # cfg.policy_hidden_layer_sizes = [256, 256]
    cfg.num_envs = 2048 // 4
    # cfg.num_eval_envs = 100
    # cfg.episode_length = 1000
    # cfg.device = "cuda"
    cfg.num_timesteps = 30_000_000 // 3
    # cfg.unroll_length = 10
    cfg.unroll_length = 5
    cfg.batch_size = 1024 // 2
    # # cfg.num_minibatches = 16
    cfg.num_minibatches = 64
    cfg.num_update_epochs = 4
    # cfg.num_update_epochs = 4
    # cfg.reward_scaling = 0.1
    # cfg.entropy_cost = 1e-2
    # cfg.discounting = 0.97
    # cfg.learning_rate = 3e-4
    return cfg


env_name = "ur10e"


td3_cfg = TD3Cfg(env_name)
# env_cfg: ConfigDict = registry.get_default_config(env_name)


times = [datetime.now()]
td3_cfg = config_override(td3_cfg)


s: State = 0

print(f"{env=}")

agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg)
# agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg)
# agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg)
# agent = TD3(obs_dim=env.observation_size, action_dim=env.action_size, cfg=td3_cfg)

metrics_history = {"eval/episode_reward": [], "total_steps": []}


def progress_fn(total_steps, metrics):
    print(env_name)
    metrics_history["eval/episode_reward"].append(metrics["eval/episode_reward"])
    metrics_history["total_steps"].append(total_steps)
    # print(metrics_history["eval/episode_reward"])
    plt.plot(
        metrics_history["total_steps"],
        metrics_history["eval/episode_reward"],
    )
    plt.savefig("tmp/ur10e.png")
    plt.cla()
    print(f"Step {total_steps}: μ Reward={metrics['eval/episode_reward']:.2f}")
    # print(f"Step {total_steps}: Reward={metrics['eval/episode_reward'][-1]:.2f}")


print(" ------------- started training -------------- ")
trainer = Trainer(
    # trainer = TrainerMJX(
    env=env,
    agent=agent,
    cfg=td3_cfg,
    # env_cfg=None,
    progress_fn=progress_fn,
)


trainer.train()

agent.save("tmp", filename="td3_checkpoint_ur10e.pth")

# Close wandb session
# session.finish()
