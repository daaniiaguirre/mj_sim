import functools
from datetime import datetime

import jax
import mujoco
from brax import System, envs
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from brax.training.agents.ppo import train as ppo
from etils import epath
from jax import numpy as jp
from mujoco import mjx


class Humanoid(PipelineEnv):
    def __init__(
        self,
        **kwargs,
    ):
        sys = self.init()

        physics_steps_per_control_step = 5
        kwargs["n_frames"] = kwargs.get("n_frames", physics_steps_per_control_step)
        kwargs["backend"] = "mjx"
        super().__init__(sys, **kwargs)

        forward_reward_weight = 1.25
        ctrl_cost_weight = 0.1
        healthy_reward = 5.0
        terminate_when_unhealthy = True
        healthy_z_range = (1.0, 2.0)
        reset_noise_scale = 1e-2
        exclude_current_positions_from_observation = True

        self._forward_reward_weight = forward_reward_weight
        self._ctrl_cost_weight = ctrl_cost_weight
        self._healthy_reward = healthy_reward
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_z_range = healthy_z_range
        self._reset_noise_scale = reset_noise_scale
        self._exclude_current_positions_from_observation = (
            exclude_current_positions_from_observation
        )

        # metrics = {
        #     "forward_reward": zero,
        #     "reward_linvel": zero,
        #     "reward_quadctrl": zero,
        #     "reward_alive": zero,
        #     "x_position": zero,
        #     "y_position": zero,
        #     "distance_from_origin": zero,
        #     "x_velocity": zero,
        #     "y_velocity": zero,
        # }

    # to track metrics while running
    # eval/walltime
    # training/sps
    # training/walltime
    # training/entropy_loss
    # training/policy_loss
    # training/total_loss
    # training/v_loss

    # eval/episode_distance_from_origin
    # eval/episode_forward_reward
    # eval/episode_reward
    # eval/episode_reward_alive
    # eval/episode_reward_linvel
    # eval/episode_reward_quadctrl
    # eval/episode_x_position
    # eval/episode_x_velocity
    # eval/episode_y_position
    # eval/episode_y_velocity
    # eval/episode_distance_from_origin_std
    # eval/episode_forward_reward_std
    # eval/episode_reward_std
    # eval/episode_reward_alive_std
    # eval/episode_reward_linvel_std
    # eval/episode_reward_quadctrl_std
    # eval/episode_x_position_std
    # eval/episode_x_velocity_std
    # eval/episode_y_position_std
    # eval/episode_y_velocity_std
    # eval/avg_episode_length
    # eval/epoch_eval_time
    # eval/sps

    # wandb.init(
    #     # set the wandb project where this run will be logged
    #     project="humanoid",
    #     # track hyperparameters and run metadata
    #     config={
    #         "learning_rate": 0.02,
    #         "epochs": 10,
    #     },
    # )

    def init(self) -> System:
        # get root path
        _HERE = epath.Path(__file__).parent.parent

        # this comes w. mjx when installed through mujoco-mjx
        model_path = epath.Path(epath.resource_path("mujoco")) / (
            "mjx/test_data/humanoid"
        )
        # build the model
        model = mujoco.MjModel.from_xml_path((model_path / "humanoid.xml").as_posix())

        # settings some configs
        model.opt.solver = mujoco.mjtSolver.mjSOL_CG
        model.opt.iterations = 6
        model.opt.ls_iterations = 6

        # create a Brax system from the model
        sys = mjcf.load_model(model)
        return sys

    def reset(self, rng: jp.ndarray) -> State:
        """Resets the environment to an initial state."""
        rng, rng1, rng2 = jax.random.split(rng, 3)

        # print(self._reset_noise_scale, type(self._reset_noise_scale))

        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self.sys.qpos0 + jax.random.uniform(
            rng1, (self.sys.nq,), minval=low, maxval=hi
        )
        qvel = jax.random.uniform(rng2, (self.sys.nv,), minval=low, maxval=hi)

        data = self.pipeline_init(qpos, qvel)

        obs = self._get_obs(data, jp.zeros(self.sys.nu))
        reward, done, zero = jp.zeros(3)
        metrics = {
            "forward_reward": zero,
            "reward_linvel": zero,
            "reward_quadctrl": zero,
            "reward_alive": zero,
            "x_position": zero,
            "y_position": zero,
            "distance_from_origin": zero,
            "x_velocity": zero,
            "y_velocity": zero,
        }
        return State(data, obs, reward, done, metrics)

    def reward(self, state: State, action: jp.ndarray) -> float:
        print("reward state", type(state))
        quit()
        data0 = state.pipeline_state
        data = self.pipeline_step(data0, action)

        com_before = data0.subtree_com[1]
        com_after = data.subtree_com[1]
        velocity = (com_after - com_before) / self.dt
        forward_reward = self._forward_reward_weight * velocity[0]

        min_z, max_z = self._healthy_z_range
        is_healthy = jp.where(data.q[2] < min_z, 0.0, 1.0)
        is_healthy = jp.where(data.q[2] > max_z, 0.0, is_healthy)
        if self._terminate_when_unhealthy:
            healthy_reward = self._healthy_reward
        else:
            healthy_reward = self._healthy_reward * is_healthy

        ctrl_cost = self._ctrl_cost_weight * jp.sum(jp.square(action))
        reward = forward_reward + healthy_reward - ctrl_cost
        return reward

    def done(self, data: State) -> bool:
        min_z, max_z = self._healthy_z_range
        is_healthy = jp.where(data.q[2] < min_z, 0.0, 1.0)
        is_healthy = jp.where(data.q[2] > max_z, 0.0, is_healthy)
        done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0

        return done

    def step(self, state: State, action: jp.ndarray) -> State:
        """Runs one timestep of the environment's dynamics."""
        data0 = state.pipeline_state
        data = self.pipeline_step(data0, action)

        reward = self.reward(state, action)

        obs = self._get_obs(data, action)
        # reward = forward_reward + healthy_reward - ctrl_cost
        done = self.done(data)
        # done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0
        # state.metrics.update(
        #     forward_reward=forward_reward,
        #     reward_linvel=forward_reward,
        #     reward_quadctrl=-ctrl_cost,
        #     reward_alive=healthy_reward,
        #     x_position=com_after[0],
        #     y_position=com_after[1],
        #     distance_from_origin=jp.linalg.norm(com_after),
        #     x_velocity=velocity[0],
        #     y_velocity=velocity[1],
        # )

        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done)

    def _get_obs(self, data: mjx.Data, action: jp.ndarray) -> jp.ndarray:
        """Observes humanoid body position, velocities, and angles."""
        position = data.qpos
        if self._exclude_current_positions_from_observation:
            position = position[2:]

        # external_contact_forces are excluded
        return jp.concatenate(
            [
                position,
                data.qvel,
                data.cinert[1:].ravel(),
                data.cvel[1:].ravel(),
                data.qfrc_actuator,
            ]
        )


envs.register_environment("humanoid", Humanoid)
# instantiate the environment
env_name = "humanoid"
env = envs.get_environment(env_name)

# define the jit reset/step functions
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)
# initialize the state
state = jit_reset(jax.random.PRNGKey(0))
rollout = [state.pipeline_state]

# grab a trajectory
for i in range(10):
    ctrl = -0.1 * jp.ones(env.sys.nu)
    state = jit_step(state, ctrl)
    rollout.append(state.pipeline_state)

train_fn = functools.partial(
    ppo.train,
    num_timesteps=20_000,
    # num_timesteps=20_000_000,
    num_evals=5,
    reward_scaling=0.1,
    episode_length=1000,
    normalize_observations=True,
    action_repeat=1,
    unroll_length=10,
    num_minibatches=24,
    num_updates_per_batch=8,
    discounting=0.97,
    learning_rate=3e-4,
    entropy_cost=1e-3,
    num_envs=3072,
    batch_size=512,
    seed=0,
)


x_data = []
y_data = []
ydataerr = []
times = [datetime.now()]

max_y, min_y = 13000, 0


def progress(num_steps, metrics: dict):
    for k, v in metrics.items():
        print(k)
    print("--------------------------------------")
    # quit()
    times.append(datetime.now())
    x_data.append(num_steps)
    y_data.append(metrics["eval/episode_reward"])
    ydataerr.append(metrics["eval/episode_reward_std"])

    # plt.xlim([0, train_fn.keywords["num_timesteps"] * 1.25])
    # plt.ylim([min_y, max_y])

    # plt.xlabel("# environment steps")
    # plt.ylabel("reward per episode")
    # plt.title(f"y={y_data[-1]:.3f}")

    # plt.errorbar(x_data, y_data, yerr=ydataerr)
    # plt.show()


make_inference_fn, params, metrics = train_fn(environment=env, progress_fn=progress)

print(f"{make_inference_fn=}")
print(f"{params=}")
print(f"{metrics=}")

print(f"time to jit: {times[1] - times[0]}")
print(f"time to train: {times[-1] - times[1]}")


# eval/walltime
# training/sps
# training/walltime
# training/entropy_loss
# training/policy_loss
# training/total_loss
# training/v_loss
# eval/episode_distance_from_origin
# eval/episode_forward_reward
# eval/episode_reward
# eval/episode_reward_alive
# eval/episode_reward_linvel
# eval/episode_reward_quadctrl
# eval/episode_x_position
# eval/episode_x_velocity
# eval/episode_y_position
# eval/episode_y_velocity
# eval/episode_distance_from_origin_std
# eval/episode_forward_reward_std
# eval/episode_reward_std
# eval/episode_reward_alive_std
# eval/episode_reward_linvel_std
# eval/episode_reward_quadctrl_std
# eval/episode_x_position_std
# eval/episode_x_velocity_std
# eval/episode_y_position_std
# eval/episode_y_velocity_std
# eval/avg_episode_length
# eval/epoch_eval_time
# eval/sps
