# Deep Reinforcement Learning in MuJoCo with Jax (MJX)

Some of the examples presented in this work can be found as MJX tutorial examples
[here](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/mjx/tutorial.ipynb#scrollTo=jDJLcI0Bv5lD) from DeepMind.

<center>

|   |   |
|---|---|
| ![here](docs/humanoid_running.gif)  | ![here](docs/panda_bring_to_target.gif)  |
| ![here](docs/barkour.gif)  | ![here](docs/barkour_continued.gif)  |

</center>

## Prerequisites

- For tracking progress and analytics we use [Weights and Biases](https://wandb.ai/site/) ([`wandb`](https://pypi.org/project/wandb/)). Be therefore sure that you have an account (it's free)
 - **Recommended**: it is recommended to run this 

## Quick Starts

To start training you can run examples by
```bash
python -m learning.gym.<file-name> # e.g. python -m learning.gym.humanoid_running
```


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

