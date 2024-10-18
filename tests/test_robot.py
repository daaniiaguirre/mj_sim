import numpy as np
import pytest

from robots import URRobot
from utils.mj import get_actuator_ctrl, get_mj_data, get_mj_model


@pytest.fixture
def setup_scene():
    scene_path = "scenes/test_scene.xml"
    m = get_mj_model(scene_path)
    d = get_mj_data(m)
    return m, d


def test_robot_q(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert len(robot.q) == 6


def test_robot_dq(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert len(robot.dq) == 6


def test_robot_ddq(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert len(robot.ddq) == 6


def test_robot_ctrl(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert len(robot.q) == 6


def test_robot_c(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert len(robot.c) == 6


def test_robot_Mq(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert robot.Mq.shape == np.zeros(shape=(6, 6)).shape


def test_robot_Mx(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert robot.Mx.shape == np.zeros(shape=(6, 6)).shape


def test_robot_Jp(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert robot.Jp.shape == np.zeros(shape=(3, 6)).shape


def test_robot_Jo(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert robot.Jo.shape == np.zeros(shape=(3, 6)).shape


def test_robot_J(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    assert robot.J.shape == np.zeros(shape=(6, 6)).shape


def test_robot_set_ctrl(setup_scene):
    m, d = setup_scene
    robot = URRobot(d, m)
    robot.set_ctrl(np.ones(robot.info.n_actuators))
    assert np.allclose(
        [get_actuator_ctrl(d, m, aid) for aid in robot.info.actuator_ids],
        np.ones(robot.info.n_actuators),
    )
