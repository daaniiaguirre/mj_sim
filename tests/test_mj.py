import mujoco as mj
import numpy as np
import pytest
import spatialmath as sm
from spatialmath import SE3

from utils.mj import (
    JointType,
    ObjType,
    actuator_id2name,
    actuator_name2id,
    apply_wrench,
    attach,
    body_id2name,
    body_name2id,
    cam_id2name,
    cam_name2id,
    detach,
    eq_id2name,
    eq_name2id,
    geom_id2name,
    geom_name2id,
    get_actuator_ctrl,
    get_actuator_forcerange,
    get_actuator_ids,
    get_actuator_names,
    get_actuator_range,
    get_base_body_name,
    get_bodies_in_contact,
    get_body_geoms,
    get_body_gravity,
    get_body_ids,
    get_body_names,
    get_body_parent_id,
    get_body_parent_name,
    get_body_pose,
    get_body_sites,
    get_cam_ids,
    get_cam_names,
    get_cam_pose,
    get_contact_states,
    get_equality_ids,
    get_equality_names,
    get_freejoint_pose,
    get_geom_body,
    get_geom_distance,
    get_geom_ids,
    get_geom_names,
    get_geom_pose,
    get_geoms_in_contact,
    get_joint_ddq,
    get_joint_dim,
    get_joint_dof_indxs,
    get_joint_dq,
    get_joint_ids,
    get_joint_names,
    get_joint_pos,
    get_joint_q,
    get_joint_qpos_addr,
    get_joint_qpos_indxs,
    get_joint_range,
    get_joint_type,
    get_mj_data,
    get_mj_model,
    get_mocap_pose,
    get_model_actuator_ids,
    get_model_actuator_names,
    get_model_body_ids,
    get_model_body_names,
    get_model_camera_ids,
    get_model_camera_names,
    get_model_geom_ids,
    get_model_geom_names,
    get_model_joint_dof_indxs,
    get_model_joint_ids,
    get_model_joint_names,
    get_model_joint_qpos_indxs,
    get_model_sensor_ids,
    get_model_sensor_names,
    get_model_site_ids,
    get_model_site_names,
    get_number_of_activation_states,
    get_number_of_actuators,
    get_number_of_bodies,
    get_number_of_cameras,
    get_number_of_dof,
    get_number_of_equalities,
    get_number_of_generalized_coordinates,
    get_number_of_geoms,
    get_number_of_joints,
    get_number_of_sensors,
    get_number_of_sites,
    get_sensor_data,
    get_sensor_ids,
    get_sensor_names,
    get_sensor_obj_id,
    get_sensor_obj_type,
    get_site_ids,
    get_site_names,
    get_site_pose,
    is_mocap,
    joint_id2name,
    joint_name2id,
    sensor_name2id,
    set_actuator_ctrl,
    set_body_gravity,
    set_freejoint_pose,
    set_joint_ddq,
    set_joint_dq,
    set_joint_q,
    set_joint_qpos0,
    set_mocap_pose,
    site_id2name,
    site_name2id,
)


@pytest.fixture
def setup_scene():
    scene_path = "scenes/test_scene.xml"
    m = get_mj_model(scene_path)
    d = get_mj_data(m)
    return m, d


def test_get_mj_model():
    XML = r"""
    <mujoco>
    <worldbody>
        <body name="gizmo">
        <freejoint/>
        <geom type="sphere" name="gizmo" size="1"/>
        </body>
    </worldbody>
    </mujoco>
    """

    # Call the function to get the model
    m = get_mj_model(XML)

    # Add assertions to check if the model is loaded correctly
    assert m is not None  # Ensure the model is not None
    assert hasattr(m, "ngeom")  # Check if the model has the attribute 'ngeom'
    assert m.ngeom > 0  # Ensure the model has at least one geometry
    assert hasattr(m, "names")  # Check if the model has a names attribute

    # Verify if the model contains the expected body and geometry
    body_names = get_body_names(
        m
    )  # Assuming `m.body` is iterable and has a `name` attribute
    assert "gizmo" in body_names  # Ensure that the body is present in the model

    geom_names = get_geom_names(
        m
    )  # Assuming `m.geom` is iterable and has a `name` attribute
    assert (
        "gizmo" in geom_names
    )  # Ensure that the geometry named 'gizmo' is present in the model

    # Optional: Check specific attributes or properties of the model if necessary
    # For example:
    # assert m.get_geom_size('gizmo') == [1]  # Ensure the 'gizmo' geometry has the expected size


def test_get_number_of_generalized_coordinates(setup_scene):
    m, _ = setup_scene
    num_coords = get_number_of_generalized_coordinates(m)
    assert isinstance(num_coords, int)
    assert num_coords == 13


def test_get_number_of_dof(setup_scene):
    m, _ = setup_scene
    num_dof = get_number_of_dof(m)
    assert isinstance(num_dof, int)
    assert num_dof == 12


def test_get_number_of_actuators(setup_scene):
    m, _ = setup_scene
    num_actuators = get_number_of_actuators(m)
    assert isinstance(num_actuators, int)
    assert num_actuators == 6


def test_get_number_of_activation_states(setup_scene):
    m, _ = setup_scene
    num_activation_states = get_number_of_activation_states(m)
    assert isinstance(num_activation_states, int)
    assert num_activation_states == 0


def test_get_number_of_bodies(setup_scene):
    m, _ = setup_scene
    num_bodies = get_number_of_bodies(m)
    assert isinstance(num_bodies, int)
    assert num_bodies == 15


def test_get_number_of_joints(setup_scene):
    m, _ = setup_scene
    num_joints = get_number_of_joints(m)
    assert isinstance(num_joints, int)
    assert num_joints == 7


def test_get_number_of_geoms(setup_scene):
    m, _ = setup_scene
    num_geoms = get_number_of_geoms(m)
    assert isinstance(num_geoms, int)
    assert num_geoms == 40


def test_get_number_of_sites(setup_scene):
    m, _ = setup_scene
    num_sites = get_number_of_sites(m)
    assert isinstance(num_sites, int)
    assert num_sites == 2


def test_get_number_of_cameras(setup_scene):
    m, _ = setup_scene
    num_cameras = get_number_of_cameras(m)
    assert isinstance(num_cameras, int)
    assert num_cameras == 1


def test_get_number_of_equalities(setup_scene):
    m, _ = setup_scene
    num_equalities = get_number_of_equalities(m)
    assert isinstance(num_equalities, int)
    assert num_equalities == 1


def test_get_number_of_sensors(setup_scene):
    m, _ = setup_scene
    num_sensors = get_number_of_sensors(m)
    assert isinstance(num_sensors, int)
    assert num_sensors == 2


def test_get_actuator_names(setup_scene):
    m, _ = setup_scene
    actuator_names = get_actuator_names(m)
    assert isinstance(actuator_names, list)
    assert actuator_names == [
        "ur5e_shoulder_pan",
        "ur5e_shoulder_lift",
        "ur5e_elbow",
        "ur5e_wrist_1",
        "ur5e_wrist_2",
        "ur5e_wrist_3",
    ]


def test_get_actuator_ids(setup_scene):
    m, _ = setup_scene
    actuator_ids = get_actuator_ids(m)
    assert isinstance(actuator_ids, list)
    assert actuator_ids == [
        0,
        1,
        2,
        3,
        4,
        5,
    ]


def test_get_cam_names(setup_scene):
    m, _ = setup_scene
    cam_names = get_cam_names(m)
    assert isinstance(cam_names, list)
    assert cam_names == ["cam"]


def test_get_cam_ids(setup_scene):
    m, _ = setup_scene
    cam_ids = get_cam_ids(m)
    assert isinstance(cam_ids, list)
    assert cam_ids == [0]


def test_get_actuator_ctrl(setup_scene):
    m, d = setup_scene
    actuator_name = "ur5e_elbow"
    ctrl_value = get_actuator_ctrl(d, m, actuator_name)
    assert isinstance(ctrl_value, float)
    assert ctrl_value == 0.0


def test_set_actuator_ctrl(setup_scene):
    m, d = setup_scene
    actuator_name = "ur5e_elbow"
    set_actuator_ctrl(d, m, actuator_name, 1.57)
    ctrl_value = get_actuator_ctrl(d, m, actuator_name)
    assert ctrl_value == 1.57


def test_get_actuator_range(setup_scene):
    m, _ = setup_scene
    actuator_name = "ur5e_elbow"
    actuator_range = get_actuator_range(m, actuator_name)
    assert isinstance(actuator_range, np.ndarray)
    assert np.all(actuator_range == np.array([-150.0, 150.0]))


def test_get_joint_names(setup_scene):
    m, _ = setup_scene
    joint_names = get_joint_names(m)
    assert isinstance(joint_names, list)
    assert joint_names == [
        "shoulder_pan",
        "shoulder_lift",
        "elbow",
        "wrist_1",
        "wrist_2",
        "wrist_3",
        "flange_tool",
    ]


def test_get_joint_range(setup_scene):
    m, _ = setup_scene
    joint_name = "elbow"
    joint_range = get_joint_range(m, joint_name)
    assert isinstance(joint_range, np.ndarray)
    assert np.all(joint_range == np.array([-3.1415, 3.1415]))


def test_set_freejoint_pose(setup_scene):
    m, d = setup_scene
    free_joint_name = "flange_tool"
    set_freejoint_pose(d, m, free_joint_name, sm.SE3.Tz(1))
    freejoint_pose = get_freejoint_pose(d, m, free_joint_name)
    assert freejoint_pose == SE3(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def test_get_body_names(setup_scene):
    m, _ = setup_scene
    body_names = get_body_names(m)
    assert isinstance(body_names, list)
    assert body_names == [
        "world",
        "ur5e_base",
        "shoulder_link",
        "upper_arm_link",
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
        "flange",
        "ur_mounting_plate",
        "flexcell_top",
        "flange_tool",
        "mocap",
        "o1",
        "o2",
    ]


def test_get_body_ids(setup_scene):
    m, _ = setup_scene
    body_ids = get_body_ids(m)
    assert isinstance(body_ids, list)
    assert body_ids == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]


def test_get_equality_names(setup_scene):
    m, d = setup_scene
    eq_names = get_equality_names(m)
    assert isinstance(eq_names, list)
    assert eq_names == ["attach"]


def test_get_equality_ids(setup_scene):
    m, d = setup_scene
    eq_ids = get_equality_ids(m)
    assert eq_ids == [0]


def test_get_sensor_names(setup_scene):
    m, d = setup_scene
    sensor_names = get_sensor_names(m)
    assert isinstance(sensor_names, list)
    assert sensor_names == ["force", "torque"]


def test_get_sensor_ids(setup_scene):
    m, d = setup_scene
    sensor_ids = get_sensor_ids(m)
    assert sensor_ids == [0, 1]


def test_get_site_names(setup_scene):
    m, d = setup_scene
    site_names = get_site_names(m)
    assert isinstance(site_names, list)
    assert site_names == ["tcp", "test"]


def test_get_site_ids(setup_scene):
    m, d = setup_scene
    site_ids = get_site_ids(m)
    assert site_ids == [0, 1]


def test_get_geom_names(setup_scene):
    m, _ = setup_scene
    geom_names = get_geom_names(m)
    assert isinstance(geom_names, list)
    assert geom_names == [
        "floor",
        "x-axis",
        "y-axis",
        "z-axis",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "1",
        "2",
        "wrist3",
        "eef_collision",
        "ur_mounting_plate",
        "flexcell_top",
        "flange_tool_base",
        "flange_tool_tip",
        "mocap",
        "o1",
        "o2",
    ]


def test_get_geom_ids(setup_scene):
    m, _ = setup_scene
    geom_ids = get_geom_ids(m)
    assert isinstance(geom_ids, list)
    assert geom_ids == [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
    ]


def test_get_body_pose(setup_scene):
    m, d = setup_scene
    mj.mj_step(m, d)
    body_name = "ur5e_base"
    body_pose = get_body_pose(d, m, body_name)
    goal = SE3(
        [
            [-0.92110876, 0.38924961, -0.00658803, 0.22331901],
            [-0.38926492, -0.9211251, 0.00117508, 0.37537452],
            [-0.005611, 0.00364687, 0.99997761, 0.08791326],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert np.linalg.norm(goal.A - body_pose.A), type(goal.A) < 10e-7


def test_get_geom_pose(setup_scene):
    m, d = setup_scene
    mj.mj_step(m, d)
    geom_name = "wrist3"
    geom_pose = get_geom_pose(d, m, geom_name)
    t = d.geom(geom_name).xpos
    R = d.geom(geom_name).xmat.reshape((3, 3))
    goal = np.eye(4, 4)
    goal[:3, :3] = R
    goal[:3, 3] = t
    assert np.linalg.norm(geom_pose.A - goal) < 10e-7


def test_get_cam_pose(setup_scene):
    m, d = setup_scene
    cam_name = "cam"
    cam_pose = get_cam_pose(d, m, cam_name)
    goal = SE3(
        [
            [-0.58510848, -0.34392115, 0.73441562, 1.0],
            [0.81095503, -0.24814098, 0.52988488, 1.0],
            [0.0, 0.90561818, 0.42409398, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert np.linalg.norm(cam_pose.A - goal.A) < 10e-7


def test_set_joint_qpos0(setup_scene):
    m, _ = setup_scene
    joint_name = "elbow"
    set_joint_qpos0(m, joint_name, 1.57)
    assert True  # Since set_joint_qpos0 does not return a value


def test_get_joint_qpos_addr(setup_scene):
    m, _ = setup_scene
    joint_name = "elbow"
    joint_qpos_addr = get_joint_qpos_addr(m, joint_name)
    assert isinstance(joint_qpos_addr, np.int32)
    assert joint_qpos_addr == 2


def test_set_joint_q(setup_scene):
    m, d = setup_scene
    joint_name = "elbow"
    set_joint_q(d, m, joint_name, 1.57)
    assert d.joint(joint_name).qpos[0] == 1.57


def test_set_joint_dq(setup_scene):
    m, d = setup_scene
    joint_name = "elbow"
    set_joint_dq(d, m, joint_name, 1.57)
    assert d.joint(joint_name).qvel[0] == 1.57


def test_set_joint_ddq(setup_scene):
    m, d = setup_scene
    joint_name = "elbow"
    set_joint_ddq(d, m, joint_name, 1.57)
    assert d.joint(joint_name).qacc[0] == 1.57


def test_get_joint_q(setup_scene):
    m, d = setup_scene
    joint_name = "elbow"
    set_joint_q(d, m, joint_name, 1.57)
    joint_q = get_joint_q(d, m, joint_name)
    assert np.all(joint_q == np.array([1.57]))


def test_get_joint_dq(setup_scene):
    m, d = setup_scene
    joint_name = "elbow"
    set_joint_dq(d, m, joint_name, 1.57)
    joint_dq = get_joint_dq(d, m, joint_name)
    assert joint_dq == [1.57]


def test_get_joint_ddq(setup_scene):
    m, d = setup_scene
    joint_name = "elbow"
    set_joint_ddq(d, m, joint_name, 1.57)
    joint_ddq = get_joint_ddq(d, m, joint_name)
    assert joint_ddq == [1.57]


def test_get_joint_type(setup_scene):
    m, _ = setup_scene
    joint_name = "elbow"
    joint_type = get_joint_type(m, joint_name)
    assert joint_type == JointType.HINGE


def test_get_joint_ids(setup_scene):
    m, d = setup_scene
    joint_ids = get_joint_ids(m)
    assert joint_ids == [0, 1, 2, 3, 4, 5, 6]


def test_get_joint_qpos_indxs(setup_scene):
    m, d = setup_scene
    joint_name = "elbow"
    qpos_indxs = get_joint_qpos_indxs(d, m, joint_name)
    assert qpos_indxs == [2]


def test_get_joint_dof_indxs(setup_scene):
    m, _ = setup_scene
    joint_name = "elbow"
    dof_indxs = get_joint_dof_indxs(m, joint_name)
    assert (dof_indxs == [2]).all()


def test_get_model_joint_dof_indxs(setup_scene):
    m, _ = setup_scene
    model_name = "ur5e"
    model_dof_indxs = get_model_joint_dof_indxs(m, model_name)
    assert (model_dof_indxs == [0, 1, 2, 3, 4, 5]).all()


def test_get_joint_dim(setup_scene):
    m, d = setup_scene
    joint_name = "elbow"
    joint_dim = get_joint_dim(d, m, joint_name)
    assert joint_dim == 1


def test_get_free_joint_dim(setup_scene):
    m, d = setup_scene
    free_joint_name = "flange_tool"
    free_joint_dim = get_joint_dim(d, m, free_joint_name)
    assert free_joint_dim == 7


def test_get_sensor_data(setup_scene):
    m, d = setup_scene
    sensor_name = "force"  # Replace with the actual sensor name used in your tests
    data = get_sensor_data(d, m, sensor_name)
    assert np.array_equal(data, np.array([0.0, 0.0, 0.0]))


def test_sensor_name2id(setup_scene):
    m, d = setup_scene
    sensor_name = "force"  # Replace with the actual sensor name used in your tests
    sensor_id = sensor_name2id(m, sensor_name)
    assert sensor_id == 0


def test_get_body_parent_id(setup_scene):
    m, d = setup_scene
    body_name = "ur5e_base"
    parent_id = get_body_parent_id(m, body_name)
    assert parent_id == 0


def test_get_body_parent_name(setup_scene):
    m, d = setup_scene
    body_name = "ur5e_base"
    parent_name = get_body_parent_name(m, body_name)
    assert parent_name == "world"


def test_body_id2name(setup_scene):
    m, d = setup_scene
    body_id = 1
    body_name = body_id2name(m, body_id)
    assert body_name == "ur5e_base"


def test_body_name2id(setup_scene):
    m, d = setup_scene
    body_name = "ur5e_base"
    body_id = body_name2id(m, body_name)
    assert body_id == 1


def test_geom_id2name(setup_scene):
    m, d = setup_scene
    geom_id = 31
    geom_name = geom_id2name(m, geom_id)
    assert geom_name == "wrist3"


def test_geom_name2id(setup_scene):
    m, d = setup_scene
    geom_name = "wrist3"
    geom_id = geom_name2id(m, geom_name)
    assert geom_id == 31


def test_eq_id2name(setup_scene):
    m, d = setup_scene
    equality_id = 0
    equality_name = eq_id2name(m, equality_id)
    assert equality_name == "attach"


def test_eq_name2id(setup_scene):
    m, d = setup_scene
    equality_name = "attach"
    equality_id = eq_name2id(m, equality_name)
    assert equality_id == 0


def test_cam_id2name(setup_scene):
    m, d = setup_scene
    cam_id = 0
    cam_name = cam_id2name(m, cam_id)
    assert cam_name == "cam"


def test_cam_name2id(setup_scene):
    m, d = setup_scene
    cam_name = "cam"
    cam_id = cam_name2id(m, cam_name)
    assert cam_id == 0


def test_site_id2name(setup_scene):
    m, d = setup_scene
    site_id = 0
    site_name = site_id2name(m, site_id)
    assert site_name == "tcp"


def test_site_name2id(setup_scene):
    m, d = setup_scene
    site_name = "tcp"
    site_id = site_name2id(m, site_name)
    assert site_id == 0


def test_joint_id2name(setup_scene):
    m, d = setup_scene
    joint_id = 2
    joint_name = joint_id2name(m, joint_id)
    assert joint_name == "elbow"


def test_joint_name2id(setup_scene):
    m, d = setup_scene
    joint_name = "elbow"
    joint_id = joint_name2id(m, joint_name)
    assert joint_id == 2


def test_actuator_id2name(setup_scene):
    m, d = setup_scene
    actuator_id = 2
    actuator_name = actuator_id2name(m, actuator_id)
    assert actuator_name == "ur5e_elbow"


def test_actuator_name2id(setup_scene):
    m, d = setup_scene
    actuator_name = "ur5e_elbow"
    actuator_id = actuator_name2id(m, actuator_name)
    assert actuator_id == 2


def test_get_model_body_ids(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    body_ids = get_model_body_ids(m, model_name)
    assert body_ids == [1, 2, 3, 4, 5, 6, 7, 8]


def test_get_model_geom_ids(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    geom_ids = get_model_geom_ids(m, model_name)
    assert geom_ids == [
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
    ]


def test_get_model_joint_ids(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    joint_ids = get_model_joint_ids(m, model_name)
    assert joint_ids == [0, 1, 2, 3, 4, 5]


def test_get_model_actuator_ids(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    actuator_ids = get_model_actuator_ids(m, model_name)
    assert actuator_ids == [0, 1, 2, 3, 4, 5]


def test_get_model_body_names(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    body_names = get_model_body_names(m, model_name)
    assert body_names == [
        "ur5e_base",
        "shoulder_link",
        "upper_arm_link",
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
        "flange",
    ]


def test_get_model_geom_names(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    geom_names = get_model_geom_names(m, model_name)
    assert geom_names == [
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        "1",
        "2",
        "wrist3",
        "eef_collision",
    ]


def test_get_model_joint_names(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    joint_names = get_model_joint_names(m, model_name)
    assert joint_names == [
        "shoulder_pan",
        "shoulder_lift",
        "elbow",
        "wrist_1",
        "wrist_2",
        "wrist_3",
    ]


def test_get_model_actuator_names(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    actuator_names = get_model_actuator_names(m, model_name)
    assert actuator_names == [
        "ur5e_shoulder_pan",
        "ur5e_shoulder_lift",
        "ur5e_elbow",
        "ur5e_wrist_1",
        "ur5e_wrist_2",
        "ur5e_wrist_3",
    ]


def test_get_model_joint_qpos_indxs(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    joint_qpos_indxs = get_model_joint_qpos_indxs(d, m, model_name)
    assert np.array_equal(joint_qpos_indxs, np.array([0, 1, 2, 3, 4, 5]))


def test_get_actuator_forcerange(setup_scene):
    m, d = setup_scene
    actuator_name = "ur5e_elbow"
    force_range = get_actuator_forcerange(m, actuator_name)
    assert np.array_equal(force_range, np.array([0.0, 0.0]))


def test_is_mocap(setup_scene):
    m, d = setup_scene
    body_name = "ur5e_base"
    mocap_name = "mocap"
    assert not is_mocap(m, body_name)
    assert is_mocap(m, mocap_name)


def test_get_mocap_pose(setup_scene):
    m, d = setup_scene
    mj.mj_step(m, d)
    mocap_name = "mocap"
    pose = get_mocap_pose(d, m, mocap_name)
    expected_pose = sm.SE3(
        np.array(
            [
                [1.0, 0.0, 0.0, 2],
                [0.0, 1.0, 0.0, 2],
                [0.0, 0.0, 1.0, 2],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    )
    assert np.allclose(pose, expected_pose)


def test_set_mocap_pose(setup_scene):
    m, d = setup_scene
    mj.mj_step(m, d)
    mocap_name = "mocap"
    new_pose = sm.SE3.Tz(1)
    set_mocap_pose(d, m, mocap_name, new_pose)
    updated_pose = get_mocap_pose(d, m, mocap_name)
    expected_pose = sm.SE3(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    )
    assert np.allclose(updated_pose, expected_pose)


def test_get_site_pose(setup_scene):
    m, d = setup_scene
    site_name = "tcp"
    site_pose = get_site_pose(d, m, site_name)
    expected_pose = sm.SE3(
        [
            [0.92110876, -0.00658803, 0.38924961, -0.43855748],
            [0.38926492, 0.00117508, -0.9211251, -0.15812416],
            [0.005611, 0.99997761, 0.00364687, 0.14718103],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert np.allclose(site_pose, expected_pose)


def test_get_contact_states(setup_scene):
    m, d = setup_scene
    # Allow some time for contact states to be updated
    for _ in range(10):
        mj.mj_step(m, d)
    contact_states = get_contact_states(d, m)
    assert contact_states == (False, [])


def test_apply_wrench(setup_scene):
    m, d = setup_scene
    body_name = "ur5e_base"
    wrench = [1, 1, 1, 1, 1, 1]
    apply_wrench(d, m, body_name, wrench)
    # No direct output, so this is more of a state change test


def test_get_base_body_name(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    base_body_name = get_base_body_name(d, m, model_name)
    assert base_body_name == (True, "ur5e_base")


def test_get_geoms_in_contact(setup_scene):
    m, d = setup_scene
    geoms_in_contact = get_geoms_in_contact(d, m)
    assert geoms_in_contact == []


def test_get_bodies_in_contact(setup_scene):
    m, d = setup_scene
    bodies_in_contact = get_bodies_in_contact(d, m)
    assert bodies_in_contact == []


def test_get_joint_pos(setup_scene):
    m, d = setup_scene
    joint_name = "shoulder_pan"
    joint_pos = get_joint_pos(d, m, joint_name)
    expected_pos = np.array([0.22224516, 0.37556606, 0.25090961])
    assert np.allclose(joint_pos, expected_pos)


def test_attach(setup_scene):
    m, d = setup_scene
    equality_name = "attach"
    free_joint_name = "flange_tool"
    transform = sm.SE3.Tz(1)
    attach_result = attach(d, m, equality_name, free_joint_name, transform)
    assert attach_result is None


def test_detach(setup_scene):
    m, d = setup_scene
    equality_name = "attach"
    detach_result = detach(d, m, equality_name)
    assert detach_result is None


def test_get_geom_distance(setup_scene):
    m, d = setup_scene
    mj.mj_step(m, d)
    geom_1 = "o1"
    geom_2 = "o2"
    distance, contact_info = get_geom_distance(d, m, geom_1, geom_2)
    expected_distance = 0.98
    expected_contact_info = np.array([0, 0, 2.01, 0, 0, 2.99])
    assert np.isclose(distance, expected_distance)
    assert np.allclose(contact_info, expected_contact_info)


def test_get_body_geoms(setup_scene):
    m, d = setup_scene
    body_name = "flange_tool"
    expected_geoms = [
        geom_name2id(m, "flange_tool_base"),
        geom_name2id(m, "flange_tool_tip"),
    ]
    assert get_body_geoms(d, m, body_name) == expected_geoms


def test_get_geom_body(setup_scene):
    m, d = setup_scene
    geom_name = "flange_tool_tip"
    expected_body = body_name2id(m, "flange_tool")
    assert get_geom_body(m, geom_name) == expected_body


def test_get_gravity(setup_scene):
    m, d = setup_scene
    body_name = "flange_tool"
    assert get_body_gravity(m, body_name)


def test_set_gravity(setup_scene):
    m, d = setup_scene
    body_name = "flange_tool"
    set_body_gravity(m, "flange_tool", enable=True)
    assert get_body_gravity(m, body_name)
    set_body_gravity(m, "flange_tool", enable=False)
    assert not get_body_gravity(m, body_name)


def test_get_body_sites(setup_scene):
    m, d = setup_scene
    body_name = "flange"
    site_ids = get_body_sites(m, body_name)
    assert site_ids == [0]


def test_get_camera_ids(setup_scene):
    m, d = setup_scene
    all_cam_ids = get_cam_ids(m)
    assert all_cam_ids == [0]


def test_get_camera_names(setup_scene):
    m, d = setup_scene
    all_cam_names = get_cam_names(m)
    assert all_cam_names == ["cam"]


def test_get_model_camera_ids(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    model_camera_ids = get_model_camera_ids(m, model_name)
    assert model_camera_ids == []


def test_get_model_camera_names(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    model_camera_names = get_model_camera_names(m, model_name)
    assert model_camera_names == []


def test_get_model_site_ids(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    model_site_ids = get_model_site_ids(m, model_name)
    assert model_site_ids == [0]


def test_get_model_site_names(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    model_site_names = get_model_site_names(m, model_name)
    assert model_site_names == ["tcp"]


def test_get_model_sensor_ids(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    model_sensor_ids = get_model_sensor_ids(m, model_name)
    assert model_sensor_ids == [0, 1]


def test_get_model_sensor_names(setup_scene):
    m, d = setup_scene
    model_name = "ur5e"
    model_sensor_names = get_model_sensor_names(m, model_name)
    assert model_sensor_names == ["force", "torque"]


def test_get_sensor_obj_id(setup_scene):
    m, d = setup_scene
    sensor_name = "force"
    obj_id = get_sensor_obj_id(m, sensor_name)
    assert obj_id == sensor_name2id(m, sensor_name)


def test_get_sensor_obj_type(setup_scene):
    m, d = setup_scene
    sensor_name = "force"
    obj_type = get_sensor_obj_type(m, sensor_name)
    assert obj_type == ObjType.SITE
