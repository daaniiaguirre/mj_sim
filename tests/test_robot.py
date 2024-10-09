import pytest

from utils.mj import get_mj_data, get_mj_model


@pytest.fixture
def setup_scene():
    scene_path = "scenes/test_scene.xml"
    m = get_mj_model(scene_path)
    d = get_mj_data(m)
    return m, d


# def test_robot(setup_scene):
#     m, d = setup_scene

#     parser = argparse.ArgumentParser(description="test.")

#     args = parser.parse_args()

#     robot = URRobot(args, d, m, URRobot.Type.UR5e)

#     q_home = [2.8, -1.5708, 1.5708, -1.5708, -1.5708, 0]
#     [set_joint_q(d, m, jn, q_home[i]) for jn, i in enumerate(q_home)]

#     T_base_ee = robot.fk(q_home)
#     q, success = robot.ik(T_base_ee)
#     print(q)
#     T0 = robot.fk(q_home)
#     T1 = robot.fk(q)

#     assert np.isclose(T0.A, T1.A)
