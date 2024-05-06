
import mujoco as mj
import time
import mujoco.viewer

import glfw

from ur5e import UR5e

from utils.rtb import make_tf

from utils.mj import (
	get_mj_data,
	get_mj_model,
	load_mj_state,
	get_sensor_data,
)

import math

import spatialmath as sm

class MjSim:
	def __init__(self, args) -> None:
		self._args = args
		self._scene_path = self._args.scene_path
		self._model      = get_mj_model(scene_path=self._scene_path)
		self._data       = get_mj_data(self._model)

		self.dt = 0.002
		self._model.opt.timestep = self.dt

		# register control loop to trigger at each timestep
		mj.set_mjcb_control(self.controller_callback)
  
		# UR5e robot interface
		self.ur5e = UR5e(args, self._data, self._model)

	def keyboard_callback(self, key) -> None:
		"""
		Method for the keyboard callback. This method should not be called explicitly.

		Parameters:
		- key: Keyboard input.

		Returns:
		- None.
		"""
		if key == glfw.KEY_SPACE:
			print("Hello, MuJoCo engineer!")
			self.ur5e.set_ee_pose(T = self.ur5e.fk(self.ur5e.q) @ sm.SE3.Tz(0.44))
			print(self.ur5e.w)

	def controller_callback(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
		"""
		Method for the controller callback. This method should not be called explicitly, 
		but is invoked at each time step.

		Parameters:
		- model (mj.MjModel): MuJoCo model instance.
		- data (mj.MjData): MuJoCo data instance.

		Returns:
		- None.
		"""
		if not self._args.manual:
			self.ur5e.step()

	def run(self) -> None:
		"""
		Method for running the MuJoCo viewer main loop.

		Returns:
		- None.
		"""
		with mj.viewer.launch_passive(model=self._model, data=self._data, key_callback=self.keyboard_callback) as viewer:

			# load initial state
			load_mj_state(self._model, self._data, "home")
			mj.mj_step(self._model, self._data)

			# Toggle site frame visualization.
			if self._args.show_attachment_site_frame:
				viewer.opt.frame = mj.mjtFrame.mjFRAME_SITE

			while viewer.is_running():
				step_start = time.time()

				# Step the simulation.
				mj.mj_step(self._model, self._data)

				viewer.sync()
				time_until_next_step = self.dt - (time.time() - step_start)
				if time_until_next_step > 0:
					time.sleep(time_until_next_step)