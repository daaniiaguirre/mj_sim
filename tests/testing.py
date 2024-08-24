from threading import Lock

import mujoco as mj
import spatialmath as sm

from robots import URRobot

from utils.mj import (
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
    get_actuator_id,
    get_actuator_names,
    get_actuator_range,
    get_base_body_name,
    get_body_id,
    get_body_ids,
    get_body_names,
    get_body_parent_id,
    get_body_parent_name,
    get_body_pose,
    get_cam_pose,
    get_contact_states,
    get_equality_id,
    get_freejoint_pose,
    get_geom_distance,
    get_geom_id,
    get_geom_ids,
    get_geom_names,
    get_geom_pose,
    get_geoms_in_contact,
    get_joint_ddq,
    get_joint_dim,
    get_joint_dof_indxs,
    get_joint_dq,
    get_joint_id,
    get_joint_ids,
    get_joint_names,
    get_joint_pos,
    get_joint_q,
    get_joint_qpos_addr,
    get_joint_qpos_indxs,
    get_joint_range,
    get_joint_type,
    get_mj_camera,
    get_mj_context,
    get_mj_data,
    get_mj_model,
    get_mj_options,
    get_mj_perturbation,
    get_mj_scene,
    get_mj_window,
    get_mocap_pose,
    get_model_actuator_ids,
    get_model_actuator_names,
    get_model_body_ids,
    get_model_body_names,
    get_model_geom_ids,
    get_model_geom_names,
    get_model_joint_dof_indxs,
    get_model_joint_ids,
    get_model_joint_names,
    get_model_joint_qpos_indxs,
    get_number_of_activation_states,
    get_number_of_actuators,
    get_number_of_bodies,
    get_number_of_cameras,
    get_number_of_dof,
    get_number_of_equalities,
    get_number_of_generalized_coordinates,
    get_number_of_geoms,
    get_number_of_joints,
    get_number_of_sites,
    get_sensor_data,
    get_site_id,
    get_site_pose,
    is_mocap,
    joint_id2name,
    joint_name2id,
    sensor_name2id,
    set_actuator_ctrl,
    set_freejoint_pose,
    set_joint_ddq,
    set_joint_dq,
    set_joint_q,
    set_joint_qpos0,
    set_mocap_pose,
    site_id2name,
    site_name2id,
    get_bodies_in_contact
)

XML = r"""
<mujoco>
  <worldbody>
    <body>
      <freejoint/>
      <geom type="sphere" name="gizmo" size="1"/>
    </body>
  </worldbody>
</mujoco>
"""
scene_path = "scenes/scene.xml"
m = get_mj_model(scene_path)
d = get_mj_data(m)
mj.mj_step(m, d)
joint_name = "elbow"
joint_id = joint_name2id(m, joint_name)

body_name = "ur5e_base"
body_id = body_name2id(m, body_name)

mocap_name = "mocap"

geom_name = "wrist3"
geom_id = geom_name2id(m, geom_name)

equality_name = "attach"
equality_id = eq_name2id(m, equality_name)

cam_name = "cam"
cam_id = cam_name2id(m, cam_name)

site_name = "tcp"
site_id = site_name2id(m, site_name)

actuator_name = "ur5e_elbow"
actuator_id = actuator_name2id(m, actuator_name)

free_joint_name = "flange_tool"
model_name = "ur5e"
sensor_name = "force"

state_name = "state"

lock = Lock()

mj_structs = False

print(f"{get_number_of_generalized_coordinates(m)=}")
print(f"{get_number_of_dof(m)=}")
print(f"{get_number_of_actuators(m)=}")
print(f"{get_number_of_activation_states(m)=}")
print(f"{get_number_of_bodies(m)=}")
print(f"{get_number_of_joints(m)=}")
print(f"{get_number_of_geoms(m)=}")
print(f"{get_number_of_sites(m)=}")
print(f"{get_number_of_cameras(m)=}")
print(f"{get_number_of_equalities(m)=}")
print(f"{get_actuator_names(m)=}")
print(f"{get_actuator_ctrl(d,m, actuator_name)=}")
print(f"{set_actuator_ctrl(d,m, actuator_name,1.57)=}")
print(f"{get_actuator_ctrl(d,m, actuator_name)=}")
print(f"{get_actuator_range(m, actuator_name)=}")
print(f"{get_joint_names(m)=}")
print(f"{get_joint_range(m,joint_name)=}")
print(f"{set_freejoint_pose(d,m,free_joint_name, sm.SE3.Tz(1))=}")
print(f"{get_freejoint_pose(d,m,free_joint_name)=}")
print(f"{get_body_names(m)=}")
print(f"{get_body_id(m,body_name)=}")
print(f"{get_body_ids(m)=}")
print(f"{get_geom_names(m)=}")
print(f"{get_geom_ids(m)=}")
print(f"{get_body_pose(d,m,body_name)=}")
print(f"{get_geom_pose(d,m,geom_name)=}")
print(f"{get_geom_id(d,geom_name)=}")
print(f"{get_cam_pose(d,m,cam_name)=}")
print(f"{set_joint_qpos0(m,joint_name,1.57)=}")
print(f"{get_joint_qpos_addr(m,joint_name)=}")
print(f"{set_joint_q(d,m,joint_name,1.57)=}")
print(f"{set_joint_dq(d,m,joint_name,1.57)=}")
print(f"{set_joint_ddq(d,m,joint_name,1.57)=}")

print(f"{get_joint_q(d,m,joint_name)=}")
print(f"{get_joint_dq(d,m,joint_name)=}")
print(f"{get_joint_ddq(d,m,joint_name)=}")

print(f"{get_joint_type(m,joint_name)=}")

print(f"{get_joint_id(d,m,joint_name)=}")
print(f"{get_joint_ids(d,m)=}")

print(f"{get_joint_qpos_indxs(d,m,joint_name)=}")
print(f"{get_joint_dof_indxs(m,joint_name)=}")
print(f"{get_model_joint_dof_indxs(m, model_name)=}")

print(f"{get_joint_dim(d,m, joint_name)=}")
print(f"{get_joint_dim(d,m, free_joint_name)=}")

print(f"{get_mj_model(XML)=}")
if mj_structs:
    print(f"{get_mj_camera()=}")
    print(f"{get_mj_options()=}")
    print(f"{get_mj_window(m,d, lambda x:x)=}")
    print(f"{get_mj_scene(m)=}")
    print(f"{get_mj_perturbation()=}")
    print(f"{get_mj_context()=}")

print(f"{get_sensor_data(d,m,sensor_name)=}")
print(f"{sensor_name2id(m,sensor_name)=}")
print(f"{get_actuator_id(m,actuator_name)=}")


print(f"{get_body_parent_id(m,body_name)=}")
print(f"{get_body_parent_name(m,body_name)=}")

print(f"{body_id2name(m,body_id)=}")
print(f"{body_name2id(m,body_name)=}")

print(f"{geom_id2name(m,geom_id)=}")
print(f"{geom_name2id(m,geom_name)=}")

print(f"{eq_id2name(m,equality_id)=}")
print(f"{eq_name2id(m,equality_name)=}")

print(f"{get_equality_id(m,equality_name)=}")

print(f"{cam_id2name(m,cam_id)=}")
print(f"{cam_name2id(m,cam_name)=}")

print(f"{site_id2name(m,site_id)=}")
print(f"{site_name2id(m,site_name)=}")

print(f"{joint_id2name(m,joint_id)=}")
print(f"{joint_name2id(m,joint_name)=}")

print(f"{actuator_id2name(m,actuator_id)=}")
print(f"{actuator_name2id(m,actuator_name)=}")


print(f"{get_model_body_ids(m,model_name)=}")
print(f"{get_model_geom_ids(m,model_name)=}")
print(f"{get_model_joint_ids(m,model_name)=}")
print(f"{get_model_actuator_ids(m,model_name)=}")
print(f"{get_model_body_names(m,model_name)=}")
print(f"{get_model_geom_names(m,model_name)=}")
print(f"{get_model_joint_names(m,model_name)=}")
print(f"{get_model_actuator_names(m,model_name)=}")


print(f"{get_model_joint_qpos_indxs(d,m,model_name)=}")
print(f"{get_actuator_forcerange(m,actuator_name)=}")

print(f"{is_mocap(m,body_name)=}")
print(f"{is_mocap(m,mocap_name)=}")

print(f"{get_mocap_pose(d, m, mocap_name)=}")
print(f"{set_mocap_pose(d, m, mocap_name, sm.SE3.Tz(1))=}")
print(f"{get_mocap_pose(d, m, mocap_name)=}")

print(f"{get_site_pose(d, m, site_name)=}")
print(f"{get_site_id(d, site_name)=}")

item = "ur_mounting_plate"

# wait a bot for contact states
for i in range(10):
    mj.mj_step(m, d)

print(f"{get_contact_states(d, m)=}")
print(f"{apply_wrench(d,m, body_name, [1, 1, 1, 1, 1, 1])=}")
print(f"{get_base_body_name(d, m, model_name)=}")
print(f"{get_geoms_in_contact(d, m)=}")
print(f"{get_bodies_in_contact(d, m)=}")
print(f"{get_joint_pos(d, m, joint_name)=}")

print(f"{attach(d, m, equality_name,free_joint_name,sm.SE3.Tz(1))=}")
print(f"{detach(d, m, equality_name)=}")
print(f"{get_geom_distance(d, m, geom_name, item)=}")
