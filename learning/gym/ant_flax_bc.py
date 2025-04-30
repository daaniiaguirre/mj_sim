import functools
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Tuple

import jax
import tyro
from brax import envs
from brax.envs.ant import Ant
from brax.io import model
from flax.training import orbax_utils
from orbax import checkpoint as ocp

import wandb
from learning.algos.flax.bc import networks as bc_networks
from learning.algos.flax.bc import train as bc
from learning.algos.flax.td3 import networks as td3_networks
from learning.algos.flax.td3.networks import make_td3_networks
from utils.args import Args
from utils.learning import (
    create_data_directory,
    generate_demo_video,
    save_frames_as_video,
)


@dataclass(frozen=True)
class AntArgs(Args):
    """
    Configuration arguments for training and environment setup.
    """

    env_name: str = Path(__file__).stem
    algo: Callable = bc.train
    num_evals: int = 10
    num_envs: int = 100
    max_replay_size: int = 1_000_000
    demo_length: int = 100 * Args.batch_size
    dagger_steps: int = 20
    epochs: int = 4
    learning_rate: float = 3e-4
    eval_length: Optional[int] = 100  # Will be set to episode_length if None
    episode_length: Optional[int] = 100  # Will be set to episode_length if None


def main(args: AntArgs):
    # Initialize wandb
    session = wandb.init(
        project=args.env_name,
        config=args.__dict__,
    )

    # Setup paths
    session_path = create_data_directory(
        environment_name=args.env_name, session_name=session.name
    )

    # Register and get environment
    envs.register_environment(args.env_name, Ant)
    env = envs.get_environment(args.env_name, backend=args.backend)
    env = envs.training.wrap(env, episode_length=128, action_repeat=1)

    # Set eval_length if not provided
    if args.eval_length is None:
        args.eval_length = args.episode_length

    # Load teacher policy
    _TEACHER_MODEL_PATH = (
        Path(__file__).parent.parent / "data/ant_flax_td3/light-wood-7/model"
    )
    td3_network = make_td3_networks(
        observation_size=env.observation_size,
        action_size=env.action_size,
    )
    make_policy = td3_networks.make_inference_fn(td3_network)
    params = model.load_params(_TEACHER_MODEL_PATH)
    policy = make_policy(params=params, exploration_noise=0.0, noise_clip=0.0)

    # Training callbacks
    times = [datetime.now()]

    def evaluation_callback(step: int, metrics: dict):
        """Callback for reporting metrics to wandb."""
        times.append(datetime.now())
        wandb.log(metrics, step=step)

    def policy_params_fn(current_step: int, make_inference_fn: Callable, params: Tuple):
        """Callback for saving policy checkpoints and generating videos."""
        running_stats, policy_params = params[0], params[1]
        policy = make_inference_fn((running_stats, policy_params))

        frames = generate_demo_video(
            policy=policy, env_name=args.env_name, camera_name="track"
        )

        step_number = str(current_step).zfill(len(str(args.num_timesteps)))
        wandb.log(
            {f"{session.name} demo: step {step_number}": wandb.Video(frames, fps=60)},
            step=current_step,
        )

        # Save checkpoint
        orbax_checkpointer = ocp.PyTreeCheckpointer()
        save_args = orbax_utils.save_args_from_target(params)
        path = session_path / "checkpoints" / f"{current_step}"
        orbax_checkpointer.save(path, params, save_args=save_args)

    network_factory = functools.partial(
        bc_networks.make_bc_networks,
        policy_hidden_layer_sizes=(32,),
        policy_obs_key="state",
        vision=False,
    )

    # Configure training function
    train_fn = functools.partial(
        args.algo,
        env=env,
        teacher_inference_fn=policy,
        demo_length=6,
        num_envs=50,
        eval_length=128,
        num_evals=3,
        num_eval_envs=10,
        dagger_steps=20,
        batch_size=50,
        learning_rate=3e-3,
        epochs=4,
        network_factory=network_factory,
        reset=False,
    )

    # Run training
    make_inference_fn, params, metrics = train_fn()

    # Final logging
    metrics["time_to_jit"] = (times[1] - times[0]).total_seconds()
    metrics["time_to_train"] = (times[-1] - times[1]).total_seconds()
    wandb.log(metrics)

    # Save final model and video
    model.save_params(session_path / "model", params)
    final_policy = make_inference_fn(params=params)
    frames = generate_demo_video(
        policy=final_policy, env_name=args.env_name, camera_name="track"
    )
    save_frames_as_video(frames, session_path / "vid.mp4")
    print(f"Demo video saved at: {session_path / 'vid.mp4'}")


if __name__ == "__main__":
    args = tyro.cli(AntArgs, description=__doc__)
    main(args)
