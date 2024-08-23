import argparse
import time
from threading import Lock
from typing import Tuple, Union

import mujoco as mj
import numpy as np
import torch

from robots import BaseRobot
from utils.mj import set_actuator_ctrl, set_joint_q


def Bool(x):
    return str(x).lower() in ["true", "1", "yes"]


def Callable(callable_name: str):
    # Get the function object from the global namespace
    callable = globals().get(callable_name)
    if callable is None or not callable(callable):
        raise argparse.ArgumentTypeError(f"Function '{callable_name}' not found")
    return callable


def r(args, robot: BaseRobot) -> float:
    punishment = robot.q[0] if robot.q[0] < 0 else -robot.q[0]
    reward = args.t
    return punishment + reward


def d(args, robot) -> bool:
    if args.t > args.episode_timeout:
        return True
    if np.abs(robot.q) > np.deg2rad(45):
        return True
    return False


def o(args, robot) -> np.ndarray:
    return np.array(robot.q)


def step(
    args,
    a: Union[np.ndarray, list, torch.Tensor],
    robot,
) -> Tuple[np.ndarray, float, bool, dict]:
    """
    Placeholder function.

    Returns:
        Tuple: A tuple.
    """

    # action -> set robot ctrl (BaseRobot) -> mj.step(data,model) -> o2, r, d

    if isinstance(a, list):
        a = np.array(a)
    if isinstance(a, torch.Tensor):
        a = a.numpy()

    robot.set_ctrl(a)

    mj.mj_step(robot._model, robot._data)

    return (
        args.observation_function(args, robot),
        args.reward_function(args, robot),
        args.done_function(args, robot),
        {"t": time.time()},
    )


def reset(
    args, robot: BaseRobot, restart_state: str, lock: Lock
) -> Tuple[np.ndarray, dict]:
    noise_max = np.deg2rad(15)
    sign = 1 if np.random.random() < 0.5 else -1
    noise = sign * (np.random.random() * noise_max)

    set_joint_q(robot._data, robot._model, "pivot", noise)
    set_actuator_ctrl(robot._data, robot._model, "motor", 0)

    return o(args, robot), {}
