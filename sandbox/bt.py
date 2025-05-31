import functools
import time
from collections import defaultdict
from typing import Any, Callable, Dict, Optional, Tuple

import brax
import distrax
import flax.linen as nn
import gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
import torch.nn as tnn
import torch.optim as optim
from brax import envs
from brax.envs import wrappers
from flax.training import train_state
from gym.vector import SyncVectorEnv
from torch.distributions import Normal


class TorchlikeTrainingLoop:
    def __init__(
        self,
        env_name: str,
        agent_fn: Callable,
        num_envs: int = 2048,
        num_steps: int = 20,
        num_minibatches: int = 32,
        num_epochs: int = 4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        learning_rate: float = 3e-4,
        normalize_advantages: bool = True,
        seed: int = 1,
    ):
        # Environment setup
        env = envs.create(env_name, batch_size=num_envs)
        self.env = wrappers.EpisodeWrapper(env, episode_length=1000, action_repeat=1)
        self.reset_fn = jax.jit(self.env.reset)
        self.step_fn = jax.jit(self.env.step)

        # Initialize RNG keys
        self.key = jax.random.PRNGKey(seed)
        self.key, env_key = jax.random.split(self.key)

        # Initialize environment states
        self.env_state = self.reset_fn(env_key)

        # Agent setup
        self.agent = agent_fn(
            observation_space=self.env.observation_size,
            action_space=self.env.action_size,
        )

        # Initialize agent parameters
        self.key, agent_key = jax.random.split(self.key)
        dummy_obs = jnp.zeros((1, self.env.observation_size))
        self.params = self.agent.init(agent_key, dummy_obs)

        # Optimizer setup
        self.tx = optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate=learning_rate, eps=1e-5),
        )
        self.opt_state = self.tx.init(self.params)

        # Training parameters
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.num_minibatches = num_minibatches
        self.num_epochs = num_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.normalize_advantages = normalize_advantages

        # Storage for rollout data
        self.batch_size = num_envs * num_steps
        self.minibatch_size = self.batch_size // num_minibatches
        self.storage = {
            "obs": jnp.zeros((num_steps, num_envs, self.env.observation_size)),
            "actions": jnp.zeros((num_steps, num_envs, self.env.action_size)),
            "logprobs": jnp.zeros((num_steps, num_envs)),
            "rewards": jnp.zeros((num_steps, num_envs)),
            "dones": jnp.zeros((num_steps, num_envs)),
            "values": jnp.zeros((num_steps, num_envs)),
        }

        # Metrics tracking
        self.metrics = defaultdict(list)
        self.start_time = time.time()

    @functools.partial(jax.jit, static_argnums=(0,))
    def collect_rollouts(
        self,
        params: Any,
        env_state: brax.envs.State,
        key: jax.random.PRNGKey,
    ) -> Tuple[Dict[str, jnp.ndarray], brax.envs.State, Dict[str, float]]:
        """Collect trajectories using current policy."""

        def step_fn(carry, _):
            params, env_state, key = carry
            key, action_key = jax.random.split(key)

            # Get action from agent
            obs = env_state.obs
            action, logprob, value = self.agent.apply(params, obs)

            # Step environment
            env_state = self.step_fn(env_state, action)

            # Store transition
            transition = {
                "obs": obs,
                "actions": action,
                "logprobs": logprob,
                "values": value,
                "rewards": env_state.reward,
                "dones": env_state.done,
            }

            return (params, env_state, key), transition

        # Scan through steps
        (params, env_state, key), transitions = jax.lax.scan(
            step_fn,
            (params, env_state, key),
            None,
            length=self.num_steps,
        )

        # Compute advantages and returns
        next_obs = env_state.obs
        next_value = self.agent.apply(params, next_obs)[2]  # Get value only

        advantages = jnp.zeros_like(transitions["rewards"])
        lastgaelam = 0

        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                nextnonterminal = 1.0 - env_state.done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - transitions["dones"][t + 1]
                nextvalues = transitions["values"][t + 1]

            delta = (
                transitions["rewards"][t]
                + self.gamma * nextvalues * nextnonterminal
                - transitions["values"][t]
            )
            advantages = advantages.at[t].set(
                lastgaelam=delta
                + self.gamma * self.gae_lambda * nextnonterminal * lastgaelam
            )

        returns = advantages + transitions["values"]

        # Flatten the batch
        batch_data = {
            "obs": transitions["obs"].reshape((-1, self.env.observation_size)),
            "actions": transitions["actions"].reshape((-1, self.env.action_size)),
            "logprobs": transitions["logprobs"].reshape(-1),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
            "values": transitions["values"].reshape(-1),
        }

        # Compute metrics
        episode_returns = env_state.info["returned_episode_returns"]
        episode_lengths = env_state.info["returned_episode_lengths"]

        metrics = {
            "episode_reward": jnp.mean(episode_returns[episode_returns > 0]),
            "episode_length": jnp.mean(episode_lengths[episode_lengths > 0]),
            "fps": int(
                self.num_steps * self.num_envs / (time.time() - self.start_time)
            ),
        }

        return batch_data, env_state, metrics

    @functools.partial(jax.jit, static_argnums=(0,))
    def update_agent(
        self,
        params: Any,
        opt_state: Any,
        batch_data: Dict[str, jnp.ndarray],
        key: jax.random.PRNGKey,
    ) -> Tuple[Any, Any, Dict[str, jnp.ndarray]]:
        """Update agent using collected data."""

        def loss_fn(params, minibatch):
            # Get new action probabilities and value
            obs = minibatch["obs"]
            actions = minibatch["actions"]
            old_logprob = minibatch["logprobs"]
            advantages = minibatch["advantages"]
            returns = minibatch["returns"]

            new_action, new_logprob, new_value = self.agent.apply(params, obs, actions)

            # Policy loss
            logratio = new_logprob - old_logprob
            ratio = jnp.exp(logratio)

            # Clipped surrogate objective
            pg_loss1 = -advantages * ratio
            pg_loss2 = -advantages * jnp.clip(
                ratio, 1 - self.clip_eps, 1 + self.clip_eps
            )
            pg_loss = jnp.maximum(pg_loss1, pg_loss2).mean()

            # Value loss
            v_loss = 0.5 * ((new_value - returns) ** 2).mean()

            # Entropy loss
            entropy_loss = (
                -new_logprob.mean()
            )  # Negative because we want to maximize entropy

            # Total loss
            loss = pg_loss + self.vf_coef * v_loss + self.ent_coef * entropy_loss

            # Additional metrics
            approx_kl = ((ratio - 1) - logratio).mean()
            clip_frac = jnp.mean(jnp.abs(ratio - 1) > self.clip_eps)

            return loss, {
                "policy_loss": pg_loss,
                "value_loss": v_loss,
                "entropy": entropy_loss,
                "approx_kl": approx_kl,
                "clip_frac": clip_frac,
            }

        # Shuffle data for minibatches
        permutation = jax.random.permutation(key, self.batch_size)
        shuffled_data = {k: v[permutation] for k, v in batch_data.items()}

        # Process minibatches
        def epoch_fn(carry, _):
            params, opt_state, key = carry
            key, perm_key = jax.random.split(key)

            def minibatch_fn(carry, idx):
                params, opt_state = carry
                start = idx * self.minibatch_size
                end = start + self.minibatch_size
                minibatch = {k: v[start:end] for k, v in shuffled_data.items()}

                # Compute gradients
                (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                    params, minibatch
                )

                # Update parameters
                updates, opt_state = self.tx.update(grads, opt_state)
                params = optax.apply_updates(params, updates)

                return (params, opt_state), metrics

            # Process all minibatches
            (params, opt_state), metrics = jax.lax.scan(
                minibatch_fn,
                (params, opt_state),
                jnp.arange(self.num_minibatches),
            )

            return (params, opt_state, key), metrics

        # Run multiple epochs
        (params, opt_state, _), all_metrics = jax.lax.scan(
            epoch_fn,
            (params, opt_state, key),
            None,
            length=self.num_epochs,
        )

        # Average metrics across epochs and minibatches
        metrics = {k: jnp.mean(v) for k, v in all_metrics.items()}
        return params, opt_state, metrics

    def train(self, total_timesteps: int, log_interval: int = 10):
        """Main training loop."""
        num_updates = total_timesteps // (self.num_envs * self.num_steps)

        for update in range(1, num_updates + 1):
            # Collect rollouts
            self.key, rollout_key = jax.random.split(self.key)
            batch_data, self.env_state, rollout_metrics = self.collect_rollouts(
                self.params, self.env_state, rollout_key
            )

            # Update agent
            self.key, update_key = jax.random.split(self.key)
            self.params, self.opt_state, update_metrics = self.update_agent(
                self.params, self.opt_state, batch_data, update_key
            )

            # Combine metrics
            metrics = {**rollout_metrics, **update_metrics}

            # Store metrics
            for k, v in metrics.items():
                self.metrics[k].append(np.array(v))

            # Log progress
            if update % log_interval == 0 or update == 1:
                self.log_metrics(update, num_updates)

    def log_metrics(self, update: int, num_updates: int):
        """Log training metrics."""
        print(f"Update {update}/{num_updates}")
        for k, v in self.metrics.items():
            if k in ["episode_reward", "episode_length", "fps"]:
                print(f"  {k}: {v[-1]:.2f}")
            else:
                print(
                    f"  {k}: {np.mean(v[-10:]):.4f}"
                )  # Moving average for training metrics
        print("")


class PPONetwork(nn.Module):
    action_dim: int
    hidden_size: int = 64

    @nn.compact
    def __call__(self, x, action=None):
        # Shared feature extractor
        x = tnn.Linear(self.hidden_size)(x)
        x = tnn.Tanh(x)
        x = tnn.Linear(self.hidden_size)(x)
        x = tnn.Tanh(x)

        # Policy head
        mean = tnn.Linear(self.action_dim)(x)
        log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))

        # Value head
        value = nn.Dense(1)(x)

        # Create distribution
        std = jnp.exp(log_std)
        dist = distrax.MultivariateNormalDiag(mean, std)

        if action is None:
            action = dist.sample(seed=self.make_rng("sample"))

        logprob = dist.log_prob(action)
        entropy = dist.entropy()
        value = jnp.squeeze(value, axis=-1)

        return action, logprob, value


# Create training loop with Brax environment
trainer = TorchlikeTrainingLoop(
    env_name="ant",  # Brax environment name
    agent_fn=lambda obs_space, act_space: PPONetwork(action_dim=act_space),
    num_envs=2048,  # Number of parallel environments
    num_steps=20,  # Steps per rollout
    num_minibatches=32,
    num_epochs=4,
    learning_rate=3e-4,
    seed=1,
)

# Start training
trainer.train(total_timesteps=10_000_000)
