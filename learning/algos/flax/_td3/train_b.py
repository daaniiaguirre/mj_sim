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
from typing import Any, Callable, Mapping, Optional, Tuple, Union

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from absl import logging
from brax import base, envs
from brax.training import acting, gradients, pmap, replay_buffers, types
from brax.training.acme import running_statistics, specs

# from brax.training.agents.td3 import losses as td3_losses
# from brax.training.agents.td3 import networks as td3_networks
from brax.training.types import Params, PRNGKey
from brax.v1 import envs as envs_v1
from etils import epath
from orbax import checkpoint as ocp

from learning.algos.flax._td3 import losses as td3_losses
from learning.algos.flax._td3 import networks as td3_networks

InferenceParams = Tuple[running_statistics.NestedMeanStd, Params]
Metrics = types.Metrics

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
    discounting: float = 0.99,
    seed: int = 0,
    batch_size: int = 256,
    min_replay_size: int = 10000,
    max_replay_size: int = 1000000,
    grad_updates_per_step: float = 1.0,
    num_evals: int = 1,
    normalize_observations: bool = False,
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
    """TD3 training.

    Args:
      environment: the environment to train
      num_timesteps: the total number of environment steps to use during training
      episode_length: the length of an environment episode
      action_repeat: the number of timesteps to repeat an action
      num_envs: the number of parallel environments to use for rollouts
      max_devices_per_host: maximum number of chips to use per host process
      num_eval_envs: the number of envs to use for evaluation
      learning_rate: learning rate for both policy and Q-function
      discounting: discounting rate
      seed: random seed
      batch_size: the batch size for each gradient update
      min_replay_size: minimum replay buffer size before training starts
      max_replay_size: maximum replay buffer size
      grad_updates_per_step: number of gradient updates per environment step
      num_evals: number of evaluations during training
      normalize_observations: whether to normalize observations
      reward_scaling: reward multiplier
      policy_delay: frequency of delayed policy updates
      noise_clip: limit for absolute value of target policy noise
      policy_noise: standard deviation of target policy noise
      tau: soft update coefficient for target networks
      deterministic_eval: whether to use deterministic policy for evaluation
      network_factory: function that generates TD3 networks
      progress_fn: callback for reporting/plotting metrics
      eval_env: optional environment for evaluation only
      policy_params_fn: callback for saving policy checkpoints
      randomization_fn: function for generating randomized environments
      restore_checkpoint_path: path for restoring previous model params
      max_grad_norm: gradient clipping norm value

    Returns:
      Tuple of (make_policy function, network params, metrics)
    """
    xt = time.time()

    process_count = jax.process_count()
    process_id = jax.process_index()
    local_device_count = jax.local_device_count()
    local_devices_to_use = local_device_count
    if max_devices_per_host:
        local_devices_to_use = min(local_devices_to_use, max_devices_per_host)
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
    num_training_steps = num_timesteps // env_step_per_training_step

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
    env_state = reset_fn(key_envs)
    obs_shape = jax.tree_util.tree_map(lambda x: x.shape[2:], env_state.obs)

    normalize = lambda x, y: x
    if normalize_observations:
        normalize = running_statistics.normalize
    td3_network = network_factory(
        obs_shape, env.action_size, preprocess_observations_fn=normalize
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
        # action_spec=env.action_spec(),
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
        sample_batch_size=batch_size * grad_updates_per_step // device_count,
    )

    # Initialize buffer state
    buffer_state = jax.pmap(replay_buffer.init)(
        jax.random.split(key_env, local_devices_to_use)
    )

    def training_step(
        carry: Tuple[TrainingState, envs.State, PRNGKey], step: int
    ) -> Tuple[Tuple[TrainingState, envs.State, PRNGKey], Metrics]:
        training_state, state, key = carry

        # Collect transition and add to replay buffer
        key, key_policy, key_step = jax.random.split(key, 3)
        policy = make_policy(
            (training_state.normalizer_params, training_state.params.policy)
        )

        # Generate action with exploration noise
        actions, _ = policy(state.obs, key_policy)
        key, key_noise = jax.random.split(key)
        noise = jax.random.normal(key_noise, actions.shape) * policy_noise
        actions = jnp.clip(
            actions + noise,
            env.action_spec().minimum,
            env.action_spec().maximum,
        )

        next_state = env.step(state, actions)
        transition = types.Transition(
            observation=state.obs,
            action=actions,
            reward=next_state.reward * reward_scaling,
            discount=1.0 - next_state.done,
            next_observation=next_state.obs,
            extras={"state_extras": next_state.info["state_extras"]},
        )

        buffer_state = training_state.buffer_state

        buffer_state = replay_buffers.ReplayBuffer.insert(buffer_state, transition)
        # buffer_state = replay_buffers.add(buffer_state, transition)
        training_state = training_state.replace(buffer_state=buffer_state)

        # Only train if we have enough samples
        def update_networks(training_state, key_step):
            # Sample batch from replay buffer
            key_step, key_sample = jax.random.split(key_step)
            samples = replay_buffers.ReplayBuffer.sample(
                buffer_state, key_sample, batch_size
            )
            samples = jax.tree_util.tree_map(
                lambda x: jnp.reshape(x, (batch_size, -1)), samples
            )

            # Update normalization params
            normalizer_params = running_statistics.update(
                training_state.normalizer_params,
                samples.observation,
                pmap_axis_name=_PMAP_AXIS_NAME,
            )

            # Perform gradient update
            (_, metrics), params, optimizer_state = gradient_update_fn(
                training_state.params,
                normalizer_params,
                samples,
                key_step,
                optimizer_state=training_state.optimizer_state,
                update_step=step,
            )

            # Update target networks
            params = td3_losses.update_target_network(params, tau)

            new_training_state = TrainingState(
                optimizer_state=optimizer_state,
                params=params,
                normalizer_params=normalizer_params,
                env_steps=training_state.env_steps + env_step_per_training_step,
                buffer_state=buffer_state,
            )
            return new_training_state, metrics

        should_update = buffer_state.size > min_replay_size
        training_state, metrics = jax.lax.cond(
            should_update,
            update_networks,
            lambda *args: (training_state, {}),
            training_state,
            key_step,
        )

        return (training_state, next_state, key), metrics

    # Initialize model params and training state
    init_params = td3_losses.TD3NetworkParams(
        policy=td3_network.policy_network.init(key_policy),
        q1=td3_network.q1_network.init(key_q1),
        q2=td3_network.q2_network.init(key_q2),
        target_policy=td3_network.policy_network.init(key_policy),
        target_q1=td3_network.q1_network.init(key_q1),
        target_q2=td3_network.q2_network.init(key_q2),
    )

    obs_spec = specs.Array(obs_shape, jnp.dtype("float32"))
    action_spec = env.action_spec()
    buffer_state = replay_buffers.ReplayBufferState.init(
        max_replay_size, obs_spec, action_spec
    )

    training_state = TrainingState(
        optimizer_state=optimizer.init(init_params),
        params=init_params,
        normalizer_params=running_statistics.init_state(obs_spec),
        env_steps=0,
        buffer_state=buffer_state,
    )

    if restore_checkpoint_path and epath.Path(restore_checkpoint_path).exists():
        logging.info("restoring from checkpoint %s", restore_checkpoint_path)
        orbax_checkpointer = ocp.PyTreeCheckpointer()
        target = training_state.normalizer_params, init_params, buffer_state
        (normalizer_params, init_params, buffer_state) = orbax_checkpointer.restore(
            restore_checkpoint_path, item=target
        )
        training_state = training_state.replace(
            normalizer_params=normalizer_params,
            params=init_params,
            buffer_state=buffer_state,
        )

    if num_timesteps == 0:
        return (
            make_policy,
            (training_state.normalizer_params, training_state.params.policy),
            {},
        )

    training_state = jax.device_put_replicated(
        training_state, jax.local_devices()[:local_devices_to_use]
    )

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

    # Run initial eval
    metrics = {}
    if process_id == 0 and num_evals > 1:
        metrics = evaluator.run_evaluation(
            _unpmap((training_state.normalizer_params, training_state.params.policy)),
            training_metrics={},
        )
        logging.info(metrics)
        progress_fn(0, metrics)

    training_walltime = 0
    current_step = 0

    for it in range(num_evals_after_init):
        logging.info("starting iteration %s %s", it, time.time() - xt)

        # Training
        for _ in range(num_training_steps // num_evals_after_init):
            # optimization
            epoch_key, local_key = jax.random.split(local_key)
            epoch_keys = jax.random.split(epoch_key, local_devices_to_use)

            # Run multiple steps per device to amortize JIT overhead
            (training_state, env_state, _), metrics = jax.lax.scan(
                training_step,
                (training_state, env_state, epoch_keys),
                jnp.arange(grad_updates_per_step),
            )

            current_step = int(_unpmap(training_state.env_steps))

        if process_id == 0:
            # Run evaluation
            metrics = evaluator.run_evaluation(
                _unpmap(
                    (training_state.normalizer_params, training_state.params.policy)
                ),
                metrics,
            )
            logging.info(metrics)
            progress_fn(current_step, metrics)
            params = _unpmap((training_state.normalizer_params, training_state.params))
            policy_params_fn(current_step, make_policy, params)

    total_steps = current_step
    assert total_steps >= num_timesteps

    pmap.assert_is_replicated(training_state)
    params = _unpmap((training_state.normalizer_params, training_state.params.policy))
    logging.info("total steps: %s", total_steps)
    pmap.synchronize_hosts()
    return (make_policy, params, metrics)
