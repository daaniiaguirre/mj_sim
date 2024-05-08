### MuJoCo Utility Functions Documentation

#### Table of Contents
1. [Introduction](#introduction)
2. [mj.py](#mjpy)
	1. [Actuators](#actuators)
		- [get_actuator_names](#get_actuator_names)
		- [get_actuator_ctrl](#get_actuator_ctrl)
		- [set_actuator_ctrl](#set_actuator_ctrl)
		- [get_actuator_range](#get_actuator_range)
	2. [Joints](#joints)
		- [get_joint_names](#get_joint_names)
		- [get_joint_value](#get_joint_value)
		- [set_joint_value](#set_joint_value)
		- [get_joint_range](#get_joint_range)
	3. [State Comparison](#state-comparison)
		- [is_done_actuator](#is_done_actuator)
		- [get_joint_actuator_diff](#get_joint_actuator_diff)
	4. [Object Pose](#object-pose)
		- [get_object_pose](#get_object_pose)
		- [set_object_pose](#set_object_pose)
	5. [Model Information](#model-information)
		- [get_body_names](#get_body_names)
		- [get_geom_names](#get_geom_names)
		- [get_body_pose](#get_body_pose)
		- [get_geom_pose](#get_geom_pose)
		- [get_actuator_id](#get_actuator_id)
		- [get_body_id](#get_body_id)
	6. [Joint Control](#joint-control)
		- [set_joint_qpos0](#set_joint_qpos0)
		- [set_joint_q](#set_joint_q)
		- [set_joint_dq](#set_joint_dq)
		- [set_joint_ddq](#set_joint_ddq)
		- [get_joint_q](#get_joint_q)
		- [get_joint_dq](#get_joint_dq)
		- [get_joint_ddq](#get_joint_ddq)
	7. [Model Loading](#model-loading)
		- [get_mj_model](#get_mj_model)
		- [get_mj_data](#get_mj_data)
		- [load_mj_state](#load_mj_state)
3. [rtb.py](#rtbpy)
	- [make_tf](#make_tf)
	- [is_R_valid](#is_R_valid)
	- [is_ori_valid](#is_ori_valid)
	- [make_R_valid](#make_R_valid)

# Introduction <a name="introduction"></a>
This document provides detailed documentation for the utility functions used to interact with the MuJoCo physics engine. These functions are designed to simplify common tasks such as accessing joint information, setting control values, and retrieving simulation data.

# mj.py

### Actuators <a name="actuators"></a>

#### get_actuator_names <a name="get_actuator_names"></a>
Retrieve a list of actuator names from the MuJoCo model.

#### get_actuator_ctrl <a name="get_actuator_ctrl"></a>
Retrieve the control value for a specific joint in the MuJoCo simulation.

#### set_actuator_ctrl <a name="set_actuator_ctrl"></a>
Set the control value for a specific joint in the MuJoCo simulation.

#### get_actuator_range <a name="get_actuator_range"></a>
Get the control range of a specific actuator in the MuJoCo model.

### Joints <a name="joints"></a>

#### get_joint_names <a name="get_joint_names"></a>
Get a list of joint names from the MuJoCo model.

#### get_joint_value <a name="get_joint_value"></a>
Retrieve the value of a specific joint in the MuJoCo simulation.

#### set_joint_value <a name="set_joint_value"></a>
Set the value of a specific joint in the MuJoCo simulation.

#### get_joint_range <a name="get_joint_range"></a>
Get the range of a specific joint in the MuJoCo model.

### State Comparison <a name="state-comparison"></a>

#### is_done_actuator <a name="is_done_actuator"></a>
Check if the joint and actuator values are within a specified epsilon difference.

#### get_joint_actuator_diff <a name="get_joint_actuator_diff"></a>
Get the difference between the joint and actuator values.

### Object Pose <a name="object-pose"></a>

#### get_object_pose <a name="get_object_pose"></a>
Get the current pose of an object in the MuJoCo simulation.

#### set_object_pose <a name="set_object_pose"></a>
Set the pose of an object in the MuJoCo simulation.

### Model Information <a name="model-information"></a>

#### get_body_names <a name="get_body_names"></a>
Retrieves the names of all bodies in the given MuJoCo model.

#### get_geom_names <a name="get_geom_names"></a>
Retrieves the names of all geoms (geometries) in the given MuJoCo model.

#### get_body_pose <a name="get_body_pose"></a>
Retrieves the pose (position and orientation) of a specific body in the MuJoCo simulation.

#### get_geom_pose <a name="get_geom_pose"></a>
Retrieves the pose (position and orientation) of a specific geom (geometry) in the MuJoCo simulation.

#### get_actuator_id <a name="get_actuator_id"></a>
Get the ID of the specified actuator in the MuJoCo model.

#### get_body_id <a name="get_body_id"></a>
Retrieves the id of a body in the given MuJoCo model.

### Joint Control <a name="joint-control"></a>

#### set_joint_qpos0 <a name="set_joint_qpos0"></a>
Sets the default position of a joint in the MuJoCo model.

#### set_joint_q <a name="set_joint_q"></a>
Sets the position (angle) of a joint in the MuJoCo simulation.

#### set_joint_dq <a name="set_joint_dq"></a>
Sets the velocity of a joint in the MuJoCo simulation.

#### set_joint_ddq <a name="set_joint_ddq"></a>
Sets the acceleration of a joint in the MuJoCo simulation.

#### get_joint_q <a name="get_joint_q"></a>
Retrieves the position (angle) of a joint in the MuJoCo simulation.

#### get_joint_dq <a name="get_joint_dq"></a>
Retrieves the velocity of a joint in the MuJoCo simulation.

#### get_joint_ddq <a name="get_joint_ddq"></a>
Retrieves the acceleration of a joint in the MuJoCo simulation.

### Model Loading <a name="model-loading"></a>

#### get_mj_model <a name="get_mj_model"></a>
Load a MuJoCo model from an XML file.

#### get_mj_data <a name="get_mj_data"></a>
Initialize a MuJoCo data structure from a given model.

#### load_mj_state <a name="load_mj_state"></a>
Loads a MuJoCo simulation state from a MuJoCo XML-included file.

# rtb.py <a name="robotics-toolbox"></a>

#### make_tf

 <a name="make_tf"></a>
Create a SE3 transformation matrix.

#### is_R_valid <a name="is_R_valid"></a>
Checks if the input matrix R is a valid 3x3 rotation matrix.

#### is_ori_valid <a name="is_ori_valid"></a>
Checks if the input orientation representation (ori) is valid.

#### make_R_valid <a name="make_R_valid"></a>
Makes the input matrix R a valid 3x3 rotation matrix.