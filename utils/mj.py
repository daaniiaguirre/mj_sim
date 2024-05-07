from typing import List, Dict, Union
import mujoco as mj
from math import degrees
import numpy as np
import spatialmath as sm
import spatialmath.base as smb
from utils.rtb import make_tf

def get_actuator_names(model: mj.MjModel) -> List[str]:
	"""
	Get a list of actuator names from the MuJoCo model.

	Returns:
	- List[str]: A list containing the names of all actuators in the MuJoCo model.
	"""
	return [model.actuator(i).name for i in range(model.nu)]

def get_actuator_ctrl(data: mj.MjData, actuator_name: str) -> float:
	"""
	Retrieve the control value for a specific joint in the MuJoCo simulation.

	Parameters:
	- actuator_name (str): The name of the joint for which the control value is to be retrieved.

	Returns:
	- float: The control value of the specified joint.
	"""
	return data.actuator(actuator_name).ctrl[0]

def set_actuator_ctrl(data: mj.MjData, actuator_name:str, ctrl:float) -> None:
	"""
	Set the control value for a specific joint in the MuJoCo simulation.

	Parameters:
	- ctrl (float): The control value to be set for the joint.
	- actuator_name (str): The name of the joint for which the control value is to be set.
	"""
	data.actuator(actuator_name).ctrl = ctrl

def get_actuator_range(model, actuator_name:str) -> List[float]:
	"""
	Get the control range of a specific actuator in the MuJoCo model.

	Parameters:
	- model: MuJoCo model object.
	- actuator_name (str): The name of the actuator.

	Returns:
	- List[float]: A list containing the control range for the specified actuator.
	"""
	return model.actuator(actuator_name).ctrlrange

def get_joint_names(model: mj.MjModel) -> List[str]:
	"""
	Get a list of joint names from the MuJoCo model.

	Parameters:
	- model (mj.MjModel): The MuJoCo model.

	Returns:
	- List[str]: A list containing the names of all joints in the MuJoCo model.
	"""
	return [model.joint(i).name for i in range(model.njnt)]

def get_joint_value(data: mj.MjData, joint_name: str, rad: bool = True) -> float:
	"""
	Retrieve the value of a specific joint in the MuJoCo simulation.

	Parameters:
	- data (mj.MjData): MuJoCo data object.
	- joint_name (str): The name of the joint for which the value is to be retrieved.
	- rad (bool, optional): If True, return the joint value in radians; if False, return in degrees (default is True).

	Returns:
	- float: The value of the specified joint.
	"""
	if joint_name == "":
		return 0
	return data.joint(joint_name).qpos[0] if rad else degrees(data.joint(joint_name).qpos[0])

def set_joint_value(data: mj.MjData, joint_name: str, q: float) -> None:
	"""
	Set the value of a specific joint in the MuJoCo simulation.

	Parameters:
	- data (mj.MjData): MuJoCo data object.
	- joint_name (str): The name of the joint for which the value is to be set.
	- q (float): The value to be set for the joint.
	"""
	data.joint(joint_name).qpos[0] = q

def get_joint_range(model, joint_name:str) -> np.ndarray:
	"""
	Get the range of a specific joint in the MuJoCo model.

	Parameters:
	- model: MuJoCo model object.
	- joint_name (str): The name of the joint.

	Returns:
	- List[float]: A list containing the range for the specified joint.
	"""
	if joint_name == "":
		return [0,0]
	return model.joint(joint_name).range

def is_done_actuator(data: mj.MjData, joint_name:str ,actuator_name: str, epsilon:float = 8e-06) -> bool:
	"""
	Check if the joint and actuator values are within a specified epsilon difference.

	Parameters:
	- data (mj.MjData): MuJoCo data object.
	- joint_name (str): The name of the joint.
	- actuator_name (str): The name of the actuator.
	- epsilon (float, optional): The acceptable difference between joint and actuator values (default is 1e-1).

	Returns:
	- bool: True if the difference is within the specified epsilon, False otherwise.
	"""
	q_joint = get_joint_value(data,joint_name)
	q_actuator = get_actuator_ctrl(data,actuator_name)
	return abs(q_joint - q_actuator) < epsilon

def get_joint_actuator_diff(data: mj.MjData, joint_name:str ,actuator_name: str) -> List[float]:
	"""
	Get the difference between the joint and actuator values.

	Parameters:
	- data (mj.MjData): MuJoCo data object.
	- joint_name (str): The name of the joint.
	- actuator_name (str): The name of the actuator.

	Returns:
	- List[float]: A list containing the difference between the joint and actuator values.
	"""
	q_joint = get_joint_value(data,joint_name)
	q_actuator = get_actuator_ctrl(data,actuator_name)
	return q_joint - q_actuator

def get_object_pose(data: mj.MjData, object_name: str) -> sm.SE3:
	"""
	Get the current pose of an object in the MuJoCo simulation.

	Parameters:
	- data (mj.MjData): MuJoCo data object.
	- object_name (str): Name of the object whose pose needs to be retrieved.

	Returns:
	- smb.SE3: The current pose of the object as a spatialmath SE3 object.
	"""
	# Retrieve the current position and quaternion orientation of the object
	xpos = data.body(object_name).xpos[:3]
	xquat = data.body(object_name).xquat

	# Convert quaternion to rotation matrix
	rotation_matrix = smb.q2r(xquat)

	# Create spatialmath SE3 object
	current_pose = make_tf(pos=xpos,ori=rotation_matrix)

	return current_pose

def set_object_pose(data: mj.MjData, model: mj.MjModel, object_name: str,
					pos: List = [0.5, 0.5, 0.5],
					ori: Union[np.ndarray, sm.SE3] = [1, 0, 0, 0],
					pose: Union[None, List[float], np.ndarray, sm.SE3] = None) -> np.ndarray:
	"""
	Set the pose of an object in the MuJoCo simulation.

	Parameters:
	- data (mj.MjData): MuJoCo data object.
	- model (mj.MjModel): MuJoCo model object.
	- object_name (str): Name of the object whose pose needs to be set.
	- pos (List): Position [x, y, z] of the object.
	- ori (Union[np.ndarray, SE3]): Orientation of the object as a quaternion [qw, qx, qy, qz] or SE3 object.
	- pose (Union[None, List[float], np.ndarray, SE3]): If provided, set the pose directly.

	Returns:
	- np.ndarray: The current pose of the object [x, y, z, qw, qx, qy, qz].
	"""

	if pose is not None:
		if isinstance(pose, sm.SE3):
			target_pose = pose
		else:
			# Assuming pose is a list or numpy array [x, y, z, qw, qx, qy, qz]
			target_pose = sm.SE3(pose[:3], pose[3:])
	else:
		# Use the provided position and orientation
		target_pose = make_tf(pos=pos, ori=ori)

	# Set the pose
	data.body(object_name).xpos[:3] = target_pose.t
	data.body(object_name).xquat[:] = smb.r2q(target_pose.R)

	# Return the current pose
	current_pose = np.concatenate([data.body(object_name).xpos[:3], data.body(object_name).xquat])
	return current_pose

def get_body_names(model: mj.MjModel) -> List[str]:
	"""
	Retrieves the names of all bodies in the given Mujoco model.

	Parameters:
		model (mj.MjModel): The Mujoco model.

	Returns:
		List[str]: A list containing the names of all bodies in the model.
	"""
	return [model.body(i).name for i in range(model.nbody)]

def get_body_id(model: mj.MjModel, body_name: str) -> int:
	"""
	Retrieves the id of a body in the given Mujoco model.

	Parameters:
		model (mj.MjModel): The Mujoco model.

	Returns:
		int: Body id of body_name
	"""
	return model.body(body_name).id

def get_geom_names(model: mj.MjModel) -> List[str]:
	"""
	Retrieves the names of all geoms (geometries) in the given Mujoco model.

	Parameters:
		model (mj.MjModel): The Mujoco model.

	Returns:
		List[str]: A list containing the names of all geoms in the model.
	"""
	return [model.geom(i).name for i in range(model.ngeom)]

def get_body_pose(body_name: str, data: mj.MjData) -> sm.SE3:
	"""
	Retrieves the pose (position and orientation) of a specific body in the Mujoco simulation.

	Parameters:
		body_name (str): The name of the body.
		data (mj.MjData): The Mujoco data associated with the simulation.

	Returns:
		SE3: The pose (position and orientation) of the specified body.
	"""

	t = data.body(body_name).xpos[:3]
	q = data.body(body_name).xquat
	return make_tf(pos=t,ori=q)

def get_geom_pose(data: mj.MjData, geom_name: str) -> sm.SE3:
	"""
	Retrieves the pose (position and orientation) of a specific geom (geometry) in the Mujoco simulation.

	Parameters:
		data (mj.MjData): The Mujoco data associated with the simulation.
		geom_name (str): The name of the geom.

	Returns:
		SE3: The pose (position and orientation) of the specified geom.
	"""
	t = data.geom(geom_name).xpos[:3]
	R = np.array(data.geom(geom_name).xmat).reshape( (3,3) )
	return make_tf(pos=t,ori=R)

def set_joint_qpos0(model: mj.MjModel, joint_name: str, qpos0:float) -> None:
	"""
	Sets the default position of a joint in the Mujoco model.

	Parameters:
		model (mj.MjModel): The Mujoco model.
		joint_name (str): The name of the joint.
		qpos0 (float): The default position to be set for the joint.
	"""
	model.joint(joint_name).qpos0 = qpos0
    
def set_joint_q(data: mj.MjData, joint_name: str, q: float, unit: str = "rad") -> None:
	"""
	Sets the position (angle) of a joint in the Mujoco simulation.

	Parameters:
		data (mj.MjData): The Mujoco data associated with the simulation.
		joint_name (str): The name of the joint.
		q (float): The position (angle) to be set for the joint.
		unit (str, optional): Unit of the position value, either "rad" (radians) or "deg" (degrees).
			Defaults to "rad".
	"""
	q = np.rad2deg(q) if unit != "rad" else q
	data.joint(joint_name).qpos = q

def set_joint_dq(data: mj.MjData, joint_name: str, dq: float) -> None:
	"""
	Sets the velocity of a joint in the Mujoco simulation.

	Parameters:
		data (mj.MjData): The Mujoco data associated with the simulation.
		joint_name (str): The name of the joint.
		dq (float): The velocity to be set for the joint.
	"""
	data.joint(joint_name).qvel = dq
    
def set_joint_ddq(data: mj.MjData, joint_name: str, ddq: float) -> None:
	"""
	Sets the acceleration of a joint in the Mujoco simulation.

	Parameters:
		data (mj.MjData): The Mujoco data associated with the simulation.
		joint_name (str): The name of the joint.
		ddq (float): The acceleration to be set for the joint.
	"""
	data.joint(joint_name).qacc = ddq

def get_joint_q(data: mj.MjData, joint_name: str) -> List[float]:
	"""
	Retrieves the position (angle) of a joint in the Mujoco simulation.

	Parameters:
		data (mj.MjData): The Mujoco data associated with the simulation.
		joint_name (str): The name of the joint.

	Returns:
		List[float]: The position (angle) of the specified joint.
	"""
	return data.joint(joint_name).qpos[0]

def get_joint_dq(data: mj.MjData, joint_name: str) -> List[float]:
	"""
	Retrieves the velocity of a joint in the Mujoco simulation.

	Parameters:
		data (mj.MjData): The Mujoco data associated with the simulation.
		joint_name (str): The name of the joint.

	Returns:
		List[float]: The velocity of the specified joint.
	"""
	return data.joint(joint_name).qvel[0]

def get_joint_ddq(data: mj.MjData, joint_name: str) -> List[float]:
	"""
	Retrieves the acceleration of a joint in the Mujoco simulation.

	Parameters:
		data (mj.MjData): The Mujoco data associated with the simulation.
		joint_name (str): The name of the joint.

	Returns:
		List[float]: The acceleration of the specified joint.
	"""
	return data.joint(joint_name).qacc[0]

def get_mj_model(scene_path: str) -> mj.MjModel:
	"""
	Load a MuJoCo model from an XML file.

	Args:
		scene_path (str): The file path to the XML scene file.

	Returns:
		mj.MjModel: The MuJoCo model loaded from the XML file.

	Raises:
		FileNotFoundError: If the specified XML file does not exist.
		ValueError: If the XML file is invalid or cannot be parsed.
	"""
	return mj.MjModel.from_xml_path(filename=scene_path)

def get_mj_data(model: mj.MjModel) -> mj.MjData:
	"""
	Initialize a MuJoCo data structure from a given model.

	Args:
		model (mj.MjModel): The MuJoCo model object for which to create the data structure.

	Returns:
		mj.MjData: The MuJoCo data structure initialized from the given model.

	Raises:
		ValueError: If the provided model object is invalid or cannot be processed.
	"""
	return mj.MjData(model)

def load_mj_state(model: mj.MjModel, data: mj.MjData, state_name: str, log: bool = True) -> None:
	"""
	Loads a Mujoco simulation state from a Mujoco XML include file.

	Parameters:
	- model (mj.MjModel): Mujoco model object.
	- data (mj.MjData): Mujoco data object to load the state into.
	- state_name (str): Name of the state to load.

	Returns:
	- None
	"""
	# with lock:
	state_id = model.keyframe(state_name).id
	mj.mj_resetDataKeyframe(model, data, state_id)
	if log:
		print(f"Loaded : \"{state_name}\" keyframe")


def get_sensor_data(data: mj.MjData) -> np.ndarray:
	"""
	Get sensor data from MuJoCo data object.

	Args:
		data (mj.MjData): MuJoCo data object.

	Returns:
		np.ndarray: Sensor data.
	"""
	return data.sensordata


def get_actuator_id(model: mj.MjModel, actuator_name: str) -> List[str]:
	"""
	Get the ID of the specified actuator in the MuJoCo model.

	Args:
		model (mj.MjModel): MuJoCo model object.
		actuator_name (str): Name of the actuator.

	Returns:
		List[str]: ID of the actuator.
	"""
	return model.actuator(actuator_name).id
