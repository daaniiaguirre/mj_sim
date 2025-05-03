# Copyright 2024 The Brax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Twin Delayed Deep Deterministic Policy Gradient (TD3) training.

See: https://arxiv.org/abs/1802.09477
"""

import functools
import time
from typing import Callable, Optional, Tuple, Union

import flax
import jax
import jax.numpy as jnp
import optax
from absl import logging
from brax import base, envs
from brax.base import State
from brax.training import acting, gradients, pmap, replay_buffers, types
from brax.training.acme import running_statistics, specs
from brax.training.types import Params, PRNGKey
from brax.v1 import envs as envs_v1
from etils import epath
from orbax import checkpoint as ocp

from learning.algos.flax._td3 import losses as td3_losses
from learning.algos.flax._td3 import networks as td3_networks

InferenceParams = Tuple[running_statistics.NestedMeanStd, Params]
Metrics = types.Metrics
Transition = types.Transition

_PMAP_AXIS_NAME = "i"


@flax.struct.dataclass
class TrainingState:
    """Contains training state for the learner."""

    optimizer_state: optax.OptState
    params: td3_losses.TD3NetworkParams
    normalizer_params: running_statistics.RunningStatisticsState
    env_steps: jnp.ndarray
    buffer_state: Optional[replay_buffers.ReplayBufferState] = None


def _unpmap(v):
    return jax.tree_util.tree_map(lambda x: x[0], v)


def _strip_weak_type(tree):
    def f(leaf):
        leaf = jnp.asarray(leaf)
        return leaf.astype(leaf.dtype)

    return jax.tree_util.tree_map(f, tree)


def train(
    environment: Union[envs_v1.Env, envs.Env],
    num_timesteps: int,
    episode_length: int,
    action_repeat: int = 1,
    num_envs: int = 1,
    max_devices_per_host: Optional[int] = None,
    num_eval_envs: int = 128,
    learning_rate: float = 1e-4,
    discounting: float = 0.9,
    seed: int = 0,
    batch_size: int = 256,
    min_replay_size: int = 10000,
    max_replay_size: int = 1000000,
    grad_updates_per_step: float = 1.0,
    num_evals: int = 1,
    normalize_observations: bool = True,
    reward_scaling: float = 1.0,
    policy_delay: int = 2,
    noise_clip: float = 0.5,
    policy_noise: float = 0.2,
    tau: float = 0.005,
    deterministic_eval: bool = True,
    network_factory: types.NetworkFactory[
        td3_networks.TD3Networks
    ] = td3_networks.make_td3_networks,
    progress_fn: Callable[[int, Metrics], None] = lambda *args: None,
    eval_env: Optional[envs.Env] = None,
    policy_params_fn: Callable[..., None] = lambda *args: None,
    randomization_fn: Optional[
        Callable[[base.System, jnp.ndarray], Tuple[base.System, base.System]]
    ] = None,
    restore_checkpoint_path: Optional[str] = None,
    max_grad_norm: Optional[float] = None,
):
    """TD3 training."""

    xt = time.time()

    process_count = jax.process_count()
    process_id = jax.process_index()
    local_device_count = jax.local_device_count()
    local_devices_to_use = local_device_count
    if max_devices_per_host:
        local_devices_to_use = min(local_devices_to_use, max_devices_per_host)
    device_count = local_devices_to_use * process_count

    logging.info(
        "Device count: %d, process count: %d (id %d), local device count: %d, "
        "devices to be used count: %d",
        jax.device_count(),
        process_count,
        process_id,
        local_device_count,
        local_devices_to_use,
    )

    # The number of environment steps executed for every training step.
    env_step_per_training_step = action_repeat * num_envs
    num_evals_after_init = max(num_evals - 1, 1)

    # Calculate prefill steps
    num_prefill_steps = max(min_replay_size // num_envs, 1)
    num_prefill_env_steps = num_prefill_steps * env_step_per_training_step
    num_training_steps = (
        num_timesteps - num_prefill_env_steps
    ) // env_step_per_training_step
    num_training_steps_per_epoch = num_training_steps // num_evals_after_init

    key = jax.random.PRNGKey(seed)
    global_key, local_key = jax.random.split(key)
    del key
    local_key = jax.random.fold_in(local_key, process_id)
    local_key, key_env, eval_key = jax.random.split(local_key, 3)
    # key_networks should be global, so that networks are initialized the same
    key_policy, key_q1, key_q2 = jax.random.split(global_key, 3)
    del global_key

    v_randomization_fn = None
    if randomization_fn is not None:
        randomization_batch_size = num_envs // local_device_count
        randomization_rng = jax.random.split(key_env, randomization_batch_size)
        v_randomization_fn = functools.partial(randomization_fn, rng=randomization_rng)

    env = envs.training.wrap(
        environment,
        episode_length=episode_length,
        action_repeat=action_repeat,
        randomization_fn=v_randomization_fn,
    )

    reset_fn = jax.jit(jax.vmap(env.reset))
    key_envs = jax.random.split(key_env, num_envs // process_count)
    key_envs = jnp.reshape(key_envs, (local_devices_to_use, -1) + key_envs.shape[1:])

    env_state: State = reset_fn(key_envs)
    obs_shape = jax.tree_util.tree_map(lambda x: x.shape[2:], env_state.obs)

    normalize = lambda x, y: x
    if normalize_observations:
        normalize = running_statistics.normalize
    td3_network = network_factory(
        env.observation_size,
        env.action_size,
        preprocess_observations_fn=normalize,
        # obs_shape, env.action_size, preprocess_observations_fn=normalize
    )

    make_policy = td3_networks.make_inference_fn(td3_network)

    optimizer = optax.adam(learning_rate=learning_rate)
    if max_grad_norm is not None:
        optimizer = optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate=learning_rate),
        )

    loss_fn = functools.partial(
        td3_losses.compute_td3_loss,
        policy_network=td3_network.policy_network,
        q_network=td3_network.q1_network,
        action_spec=env.action_spec,
        discounting=discounting,
        reward_scaling=reward_scaling,
        policy_noise=policy_noise,
        noise_clip=noise_clip,
        policy_delay=policy_delay,
    )

    gradient_update_fn = gradients.gradient_update_fn(
        loss_fn, optimizer, pmap_axis_name=_PMAP_AXIS_NAME, has_aux=True
    )

    # Create dummy transition for replay buffer
    dummy_obs = jnp.zeros(obs_shape, dtype=jnp.float32)
    dummy_action = jnp.zeros((env.action_size,), dtype=jnp.float32)

    dummy_transition = types.Transition(
        observation=dummy_obs,
        action=dummy_action,
        reward=jnp.zeros((), dtype=jnp.float32),
        discount=jnp.zeros((), dtype=jnp.float32),
        next_observation=dummy_obs,
        extras={"state_extras": {"truncation": 0.0}},
    )

    # Initialize replay buffer
    replay_buffer = replay_buffers.UniformSamplingQueue(
        max_replay_size=max_replay_size // device_count,
        dummy_data_sample=dummy_transition,
        sample_batch_size=int(batch_size * grad_updates_per_step // device_count),
    )

    def get_experience(
        normalizer_params: running_statistics.RunningStatisticsState,
        policy_params: Params,
        env_state: envs.State,
        buffer_state: replay_buffers.ReplayBufferState,
        key: PRNGKey,
    ) -> Tuple[
        running_statistics.RunningStatisticsState,
        envs.State,
        replay_buffers.ReplayBufferState,
    ]:
        # print(f"get_experience in {buffer_state.data.shape=}")
        policy = make_policy((normalizer_params, policy_params))
        key, key_noise = jax.random.split(key)
        noise = (
            jax.random.normal(key_noise, (num_envs // device_count, env.action_size))
            * policy_noise
        )

        actions, _ = policy(env_state.obs, key_noise)
        actions = jnp.clip(
            actions + noise,
            env.action_spec.low,
            env.action_spec.high,
        )

        next_state = env.step(env_state, actions)
        transition = types.Transition(
            observation=env_state.obs,
            action=actions,
            reward=next_state.reward * reward_scaling,
            discount=1.0 - next_state.done,
            next_observation=next_state.obs,
        )

        normalizer_params = running_statistics.update(
            normalizer_params,
            transition.observation,
            pmap_axis_name=_PMAP_AXIS_NAME,
        )
        # print(f"get_experience out {buffer_state.data.shape=} \n")

        return normalizer_params, next_state, buffer_state

    def prefill_replay_buffer(
        training_state: TrainingState,
        env_state: envs.State,
        buffer_state: replay_buffers.ReplayBufferState,
        key: PRNGKey,
    ) -> Tuple[TrainingState, envs.State, replay_buffers.ReplayBufferState, PRNGKey]:
        # print(
        #     f"prefill_replay_buffer in {training_state.buffer_state.data.shape=}, {buffer_state.data.shape=}"
        # )

        # # Ensure consistent device dimensions
        # if buffer_state.data.ndim == 2:  # If missing device dimension
        #     buffer_state = jax.tree_map(
        #         lambda x: x[None] if x.ndim > 0 else x, buffer_state
        #     )

        def f(carry, unused):
            training_state, env_state, buffer_state, key = carry
            # f"f in {training_state.buffer_state.data.shape=}, {buffer_state.data.shape=}"
            key, new_key = jax.random.split(key)
            new_normalizer_params, env_state, buffer_state = get_experience(
                training_state.normalizer_params,
                training_state.params.policy,
                env_state,
                buffer_state,
                key,
            )
            # new_training_state = training_state.replace(
            #     normalizer_params=new_normalizer_params,
            #     env_steps=training_state.env_steps
            #     + jnp.array([env_step_per_training_step], dtype=jnp.int32),
            # )
            new_training_state = training_state.replace(
                normalizer_params=new_normalizer_params,
                env_steps=training_state.env_steps + env_step_per_training_step,
            )
            # f"f out {new_training_state.buffer_state.data.shape=}, {buffer_state.data.shape=}"
            return (new_training_state, env_state, buffer_state, new_key), ()

        # print(
        #     f"prefill_replay_buffer out {training_state.buffer_state.data.shape=}, {buffer_state.data.shape=} \n"
        # )

        return jax.lax.scan(
            f,
            (training_state, env_state, buffer_state, key),
            (),
            length=num_prefill_steps,
        )[0]

    # prefill_replay_buffer = jax.pmap(prefill_replay_buffer, axis_name=_PMAP_AXIS_NAME)
    # Proper pmap decoration
    prefill_replay_buffer = jax.pmap(
        prefill_replay_buffer,
        axis_name=_PMAP_AXIS_NAME,
        # in_axes=(0, 0, 0, 0),  # Explicitly map all inputs
        # out_axes=(0, 0, 0, 0),  # Consistent output mapping
    )

    def training_step(carry, step):
        training_state, env_state, buffer_state, key = carry

        # 1. Collect experience (maintain device dim)
        key, experience_key = jax.random.split(key)
        normalizer_params, env_state, buffer_state = get_experience(
            training_state.normalizer_params,
            training_state.params.policy,
            env_state,
            buffer_state,
            experience_key,
        )

        # Ensure buffer_state has device dimension if coming from TrainingState
        # if buffer_state.data.ndim == 2:  # (1000000, 696)
        #     buffer_state = jax.tree_map(
        #         lambda x: x[None] if x.ndim > 0 else x, buffer_state
        #     )

        # 2. Sample batch (ensure device dim is preserved)
        key, update_key = jax.random.split(key)
        buffer_state, transitions = replay_buffer.sample(buffer_state)

        # 3. Explicitly restore device dimension if lost
        # if buffer_state.data.ndim == 2:  # If shape is (1000000, 696)
        #     buffer_state = jax.tree_map(
        #         lambda x: x[None] if x.ndim > 0 else x,  # Add device dim
        #         buffer_state,
        #     )

        # 4. Update networks and create new state
        (_, metrics), params, optimizer_state = gradient_update_fn(
            training_state.params,
            training_state.normalizer_params,
            transitions,
            update_key,
            optimizer_state=training_state.optimizer_state,
        )
        params = td3_losses.update_target_network(params, tau)

        new_training_state = TrainingState(
            optimizer_state=optimizer_state,
            params=params,
            normalizer_params=normalizer_params,
            env_steps=training_state.env_steps + env_step_per_training_step,
            # add missing device dimension
            # buffer_state=jax.tree_map(
            #     lambda x: x if x.ndim == 0 else x.reshape((1,) + x.shape), buffer_state
            # ),
            buffer_state=buffer_state,
        )

        # Ensure we maintain device dimension for output
        # if buffer_state.data.ndim == 2:
        #     buffer_state = jax.tree_map(
        #         lambda x: x[None] if x.ndim > 0 else x, buffer_state
        #     )

        # print(
        #     f"training_step out {new_training_state.buffer_state.data.shape=}, {buffer_state.data.shape=} \n"
        # )
        return (new_training_state, env_state, buffer_state, key), metrics

    def training_epoch(
        training_state: TrainingState,
        env_state: envs.State,
        buffer_state: replay_buffers.ReplayBufferState,
        key: PRNGKey,
    ) -> Tuple[TrainingState, envs.State, replay_buffers.ReplayBufferState, Metrics]:
        # buffer_state.data.shape is (1000000, 696) because training_epoch is pmapped
        # training_state.buffer_state.data.shape is (1, 1000000, 696) because pmap cannot reach the nested buffer_state
        # print(
        #     f"training_epoch in: {training_state.buffer_state.data.shape=}, {buffer_state.data.shape=}"
        # )

        def f(carry, unused):
            ts, es, bs, k = carry
            # print("f in")
            # print(f"\t{ts.buffer_state.data.shape=}")
            # print(f"\t{bs.data.shape=}")
            (ts, es, bs, k), metrics = training_step((ts, es, bs, k), unused)
            # print("f out")
            # print(f"\t{ts.buffer_state.data.shape=}")
            # print(f"\t{bs.data.shape=}")
            return (ts, es, bs, k), metrics

        # Initialize the carry properly
        init_carry = (training_state, env_state, buffer_state, key)
        # print(f"\t{training_state.buffer_state.data.shape=}")
        # print(f"\t{buffer_state.data.shape=}")

        (training_state, env_state, buffer_state, key), metrics = jax.lax.scan(
            f,
            init_carry,
            (),
            length=num_training_steps_per_epoch,
        )
        metrics = jax.tree_util.tree_map(jnp.mean, metrics)

        # print(
        #     f"training_epoch out: {training_state.buffer_state.data.shape=}, {buffer_state.data.shape=}\n"
        # )

        return training_state, env_state, buffer_state, metrics

    training_epoch = jax.pmap(training_epoch, axis_name=_PMAP_AXIS_NAME)

    # Initialize model params and training state
    init_params = td3_losses.TD3NetworkParams(
        policy=td3_network.policy_network.init(key_policy),
        q1=td3_network.q1_network.init(key_q1),
        q2=td3_network.q2_network.init(key_q2),
        target_policy=td3_network.policy_network.init(key_policy),
        target_q1=td3_network.q1_network.init(key_q1),
        target_q2=td3_network.q2_network.init(key_q2),
    )

    # if restore_checkpoint_path and epath.Path(restore_checkpoint_path).exists():
    #     logging.info("restoring from checkpoint %s", restore_checkpoint_path)
    #     orbax_checkpointer = ocp.PyTreeCheckpointer()
    #     target = training_state.normalizer_params, init_params
    #     (normalizer_params, init_params) = orbax_checkpointer.restore(
    #         restore_checkpoint_path, item=target
    #     )
    #     training_state = training_state.replace(
    #         normalizer_params=normalizer_params,
    #         params=init_params,
    #     )

    # if num_timesteps == 0:
    #     return (
    #         make_policy,
    #         (training_state.normalizer_params, training_state.params.policy),
    #         {},
    #     )

    if not eval_env:
        eval_env = environment
    eval_env = envs.training.wrap(
        eval_env,
        episode_length=episode_length,
        action_repeat=action_repeat,
    )

    evaluator = acting.Evaluator(
        eval_env,
        functools.partial(make_policy, deterministic=deterministic_eval),
        num_eval_envs=num_eval_envs,
        episode_length=episode_length,
        action_repeat=action_repeat,
        key=eval_key,
    )

    buffer_state = jax.pmap(
        lambda key: replay_buffer.init(key), axis_name=_PMAP_AXIS_NAME
    )(jax.random.split(key_env, local_devices_to_use))

    # Initialize training state with proper device dimensions
    training_state = TrainingState(
        optimizer_state=jax.pmap(lambda _: optimizer.init(init_params))(
            jnp.arange(local_devices_to_use)
        ),
        params=jax.pmap(lambda _: init_params)(jnp.arange(local_devices_to_use)),
        normalizer_params=jax.pmap(
            lambda _: running_statistics.init_state(
                specs.Array(obs_shape, jnp.dtype("float32"))
            )
        )(jnp.arange(local_devices_to_use)),
        env_steps=jnp.zeros((local_devices_to_use,), dtype=jnp.int32),
        buffer_state=buffer_state,
    )

    if restore_checkpoint_path and epath.Path(restore_checkpoint_path).exists():
        logging.info("restoring from checkpoint %s", restore_checkpoint_path)
        orbax_checkpointer = ocp.PyTreeCheckpointer()
        target = training_state.normalizer_params, init_params
        (normalizer_params, init_params) = orbax_checkpointer.restore(
            restore_checkpoint_path, item=target
        )
        training_state = training_state.replace(
            normalizer_params=normalizer_params,
            params=init_params,
        )

    if num_timesteps == 0:
        return (
            make_policy,
            (training_state.normalizer_params, training_state.params.policy),
            {},
        )

    # Run initial eval
    metrics = {}
    if process_id == 0 and num_evals > 1:
        metrics = evaluator.run_evaluation(
            # (training_state.normalizer_params, training_state.params.policy),
            _unpmap((training_state.normalizer_params, training_state.params.policy)),
            training_metrics={},
        )
        logging.info(metrics)
        progress_fn(0, metrics)

    # Prefill replay buffer
    prefill_key, local_key = jax.random.split(local_key)
    prefill_keys = jax.random.split(prefill_key, local_devices_to_use)

    training_state, env_state, buffer_state, _ = prefill_replay_buffer(
        training_state, env_state, buffer_state, prefill_keys
    )

    training_walltime = 0
    current_step = 0

    for it in range(num_evals_after_init):
        logging.info("starting iteration %s %s", it, time.time() - xt)

        # Training
        t = time.time()
        epoch_key, local_key = jax.random.split(local_key)
        epoch_keys = jax.random.split(epoch_key, local_devices_to_use)

        # print(
        #     f"main {training_state.buffer_state.data.shape=}, {buffer_state.data.shape=}"
        # )

        training_state, env_state, buffer_state, metrics = training_epoch(
            training_state, env_state, buffer_state, epoch_keys
        )
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)

        epoch_training_time = time.time() - t
        training_walltime += epoch_training_time
        sps = (
            num_training_steps_per_epoch * env_step_per_training_step
        ) / epoch_training_time
        metrics = {
            "training/sps": sps,
            "training/walltime": training_walltime,
            **{f"training/{name}": value for name, value in metrics.items()},
        }

        # current_step = int(training_state.env_steps)
        current_step = int(_unpmap(training_state.env_steps))

        if process_id == 0:
            # Run evaluation
            eval_metrics = evaluator.run_evaluation(
                # (training_state.normalizer_params, training_state.params.policy),
                _unpmap(
                    (training_state.normalizer_params, training_state.params.policy)
                ),
                metrics,
            )
            logging.info(eval_metrics)
            progress_fn(current_step, eval_metrics)
            params = (training_state.normalizer_params, training_state.params)
            # params = _unpmap((training_state.normalizer_params, training_state.params))
            policy_params_fn(current_step, make_policy, params)

    # total_steps = current_step
    # assert total_steps >= num_timesteps

    pmap.assert_is_replicated(training_state)
    params = _unpmap((training_state.normalizer_params, training_state.params.policy))
    # logging.info("total steps: %s", total_steps)
    pmap.synchronize_hosts()
    return (make_policy, params, metrics)
