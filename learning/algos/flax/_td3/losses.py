"""Twin Delayed Deep Deterministic Policy Gradient (TD3) training.

See: https://arxiv.org/abs/1802.09477
"""

from typing import Any, Optional, Tuple

import flax
import jax
import jax.numpy as jnp
from brax.training import networks, types
from brax.training.acme import running_statistics
from brax.training.types import Params

from learning.algos.flax._td3 import networks as td3_networks


@flax.struct.dataclass
class TD3NetworkParams:
    """Contains training state for the learner."""

    policy: Params
    q1: Params
    q2: Params
    target_policy: Params
    target_q1: Params
    target_q2: Params


def update_target_network(
    params: TD3NetworkParams, tau: float = 0.005
) -> TD3NetworkParams:
    """Soft update of target networks."""
    new_target_policy = jax.tree_util.tree_map(
        lambda p, tp: p * tau + tp * (1 - tau), params.policy, params.target_policy
    )
    new_target_q1 = jax.tree_util.tree_map(
        lambda q, tq: q * tau + tq * (1 - tau), params.q1, params.target_q1
    )
    new_target_q2 = jax.tree_util.tree_map(
        lambda q, tq: q * tau + tq * (1 - tau), params.q2, params.target_q2
    )
    return params.replace(
        target_policy=new_target_policy,
        target_q1=new_target_q1,
        target_q2=new_target_q2,
    )


def compute_td3_loss(
    params: TD3NetworkParams,
    normalizer_params: Params,
    transitions: types.Transition,
    rng: jnp.ndarray,
    policy_network: networks.FeedForwardNetwork,
    q_network: networks.FeedForwardNetwork,
    action_spec: Any,
    discounting: float = 0.99,
    reward_scaling: float = 1.0,
    policy_noise: float = 0.2,
    noise_clip: float = 0.5,
    policy_delay: int = 2,
    update_step: Optional[int] = None,
) -> Tuple[jnp.ndarray, types.Metrics]:
    """Computes TD3 loss.

    Args:
      params: Network parameters,
      normalizer_params: Parameters of the normalizer.
      data: Transition that with leading dimension [B, T].
      rng: Random key
      policy_network: Policy network.
      q_network: Q-value network.
      action_spec: Action specification.
      discounting: discounting,
      reward_scaling: reward multiplier.
      policy_noise: Noise added to target policy during critic update.
      noise_clip: Limit for absolute value of target policy noise.
      policy_delay: Frequency of delayed policy updates.
      update_step: Current training step.

    Returns:
      A tuple (loss, metrics)
    """
    # Put the time dimension first
    # jax.tree_util.tree_map(lambda x: print(f"{x.shape=}"), transitions)
    # transitions = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), transitions)
    # print("my transitions")
    # jax.tree_util.tree_map(lambda x: print(f"\t{x.shape=}"), transitions)
    # print(f"{transitions.action.shape=}")
    # print(f"{transitions.reward.shape=}")
    # print(f"{transitions.observation.shape=}")

    # Compute target actions with added noise (target policy smoothing)
    next_actions = policy_network.apply(
        normalizer_params, params.target_policy, transitions.next_observation
    )
    # next_actions = policy_network.apply(
    #     normalizer_params, params.target_policy, data.next_observation
    # )
    noise = jnp.clip(
        jax.random.normal(rng, next_actions.shape) * policy_noise,
        -noise_clip,
        noise_clip,
    )
    next_actions = jnp.clip(
        next_actions + noise,
        action_spec.low,
        action_spec.high,
    )
    # Split normalization for observations and actions
    normalized_obs = running_statistics.normalize(
        transitions.next_observation, normalizer_params
    )
    # Actions typically don't need normalization, but if they do, you'd need separate params
    normalized_actions = next_actions  # Or normalize with action-specific params

    # Compute target Q-values
    q1_target = q_network.apply(
        normalizer_params, params.target_q1, transitions.observation, transitions.action
    )
    q2_target = q_network.apply(
        normalizer_params, params.target_q2, transitions.observation, transitions.action
    )
    # q1_target = q_network.apply(normalizer_params, params.target_q1, q_input)
    # q2_target = q_network.apply(normalizer_params, params.target_q2, q_input)

    # print(f"{q1_target.shape=}")
    # print(f"{q2_target.shape=}")
    q_target = jnp.minimum(q1_target, q2_target).flatten()

    rewards = transitions.reward * reward_scaling
    # print(f"{q_target.shape=}")
    # print(f"{(rewards + (1 - transitions.discount) * discounting).shape=}")
    q_target = rewards + (1 - transitions.discount) * discounting * q_target

    # print(f"{q_target.shape=}")

    # Compute current Q-values
    q1 = q_network.apply(
        normalizer_params, params.q1, transitions.observation, transitions.action
    )
    q2 = q_network.apply(
        normalizer_params, params.q2, transitions.observation, transitions.action
    )
    # print(f"{q1.shape=}")
    # print(f"{q2.shape=}")

    # Critic loss (MSE between current and target Q-values)
    q1_loss = jnp.mean(jnp.square(q1 - q_target))
    q2_loss = jnp.mean(jnp.square(q2 - q_target))
    # print(f"{q1_loss.shape=}")
    # print(f"{q2_loss.shape=}")
    critic_loss = q1_loss + q2_loss
    # print(f"{critic_loss.shape=}")

    # Actor loss (only computed every policy_delay steps)
    if update_step is None or update_step % policy_delay == 0:
        current_actions = policy_network.apply(
            normalizer_params, params.policy, transitions.observation
        )
        q1_policy = q_network.apply(
            normalizer_params, params.q1, transitions.observation, current_actions
        )
        actor_loss = -jnp.mean(q1_policy)
    else:
        actor_loss = 0.0

    total_loss = critic_loss + actor_loss
    # print(f"{total_loss.shape=}")
    # print(f"{total_loss=}")
    # print(f"{critic_loss=}")
    # print(f"{q1_loss=}")
    # print(f"{q2_loss=}")

    metrics = {
        "total_loss": total_loss,
        "critic_loss": critic_loss,
        "q1_loss": q1_loss,
        "q2_loss": q2_loss,
    }

    if update_step is None or update_step % policy_delay == 0:
        metrics["actor_loss"] = actor_loss

    return total_loss, metrics
