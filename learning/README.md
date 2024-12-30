# Deep Reinforcement Learning in MuJoCo with Jax (MJX)

Some of the examples presented in this work can be found as MJX tutorial examples
[here](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/mjx/tutorial.ipynb#scrollTo=jDJLcI0Bv5lD) from DeepMind.

|   |   |
|---|---|
| ![here](docs/humanoid_running.gif)  | ![here](docs/humanoid_running.gif)  |
| ![here](docs/humanoid_running.gif)  | ![here](docs/humanoid_running.gif)  |


## Prerequisites

- for tracking progress and analytics we use [Weights and Biases](https://wandb.ai/site/) ([`wandb`](https://pypi.org/project/wandb/))
- 

## Getting Started

It is recommended to construct the functions such as reward, done, etc. and simulation setup as a [sims](/sims/) simulation, since this enables easy monitoring and debugging. Once confirmed, learning is easier and the potential mistakes are fewer.

## Make your own environment 

Environments are kept in the [`envs/`](/learning/envs/) directory.

For easy of use, please copy any of the presented environments (recommended: [`humanoid_running.py`](/learning/envs/humanoid_running.py)) and correct it for you own use.

Ensure your environment class contain the functions:
- `step()`
- `reset()`


## Train your agent

To train your agent copy any of the training scripts found in 

## Apply your agent

In [demo/](/learning/demo/) is an example file on how to load in and apply a trained policy

# FAQ

## Why are my Tyro parameters not being loaded in?

