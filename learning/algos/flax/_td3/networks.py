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

"""TD3 networks."""

from typing import Sequence, Tuple

import flax
import jax.numpy as jnp
from brax.training import networks, types
from brax.training.types import PRNGKey
from flax import linen


@flax.struct.dataclass
class TD3Networks:
    policy_network: networks.FeedForwardNetwork
    q1_network: networks.FeedForwardNetwork
    q2_network: networks.FeedForwardNetwork


def make_inference_fn(td3_networks: TD3Networks):
    """Creates params and inference function for the TD3 agent."""

    def make_policy(params: types.Params, deterministic: bool = True) -> types.Policy:
        policy_network = td3_networks.policy_network

        def policy(
            observations: types.Observation, key_sample: PRNGKey
        ) -> Tuple[types.Action, types.Extra]:
            # Note: TD3 uses deterministic policies during both training and inference
            param_subset = (params[0], params[1])  # normalizer and policy params
            actions = policy_network.apply(*param_subset, observations)
            return actions, {}

        return policy

    return make_policy


def _get_obs_state_size(obs_size: types.ObservationSize, obs_key: str) -> int:
    """Get the actual observation dimension size from possibly nested specs."""
    if isinstance(obs_size, dict):
        return obs_size[obs_key]
    elif isinstance(obs_size, tuple):
        return obs_size[0]  # Assuming first element is the size
    return obs_size  # Assume it's already a single integer


def make_td3_networks(
    observation_size: int,
    action_size: int,
    preprocess_observations_fn: types.PreprocessObservationFn = types.identity_observation_preprocessor,
    policy_hidden_layer_sizes: Sequence[int] = (256, 256),
    q_hidden_layer_sizes: Sequence[int] = (256, 256),
    activation: networks.ActivationFn = linen.relu,
    policy_obs_key: str = "state",
    q_obs_key: str = "state",
    policy_network_layer_norm: bool = True,
    # policy_network_layer_norm: bool = False,
    q_network_layer_norm: bool = True,
    # q_network_layer_norm: bool = False,
) -> TD3Networks:
    """Make TD3 networks with preprocessor."""

    # Create base policy network without final activation
    base_policy_network = networks.make_policy_network(
        action_size,
        observation_size,
        preprocess_observations_fn=preprocess_observations_fn,
        hidden_layer_sizes=policy_hidden_layer_sizes,
        activation=activation,
        obs_key=policy_obs_key,
        layer_norm=policy_network_layer_norm,
    )

    # Wrap the policy network to add tanh activation
    def policy_apply(processor_params, policy_params, obs):
        logits = base_policy_network.apply(processor_params, policy_params, obs)
        return jnp.tanh(logits)  # Add tanh activation here

    policy_network = networks.FeedForwardNetwork(
        init=base_policy_network.init, apply=policy_apply
    )

    q1_network = networks.make_q_network(
        obs_size=observation_size,
        action_size=action_size,
        preprocess_observations_fn=preprocess_observations_fn,
        hidden_layer_sizes=q_hidden_layer_sizes,
        activation=activation,
        layer_norm=q_network_layer_norm,
        n_critics=1,
    )
    q2_network = networks.make_q_network(
        obs_size=observation_size,
        action_size=action_size,
        preprocess_observations_fn=preprocess_observations_fn,
        hidden_layer_sizes=q_hidden_layer_sizes,
        activation=activation,
        layer_norm=q_network_layer_norm,
        n_critics=1,
    )

    return TD3Networks(
        policy_network=policy_network,
        q1_network=q1_network,
        q2_network=q2_network,
    )
