import time
from threading import Lock

import glfw
import mujoco as mj
import mujoco.viewer

from learning.algos import TD3
from learning.helpers import o
from learning.robots import InvPenMotor
from utils.mj import get_mj_data, get_mj_model
from utils.sim import train


class DRLSim:
    def __init__(self, args) -> None:
        self._args = args
        self._scene_path = self._args.scene_path
        self._model = get_mj_model(scene_path=self._scene_path)
        self._data = get_mj_data(self._model)

        self._lock = Lock()

        self.dt = 0.002
        self._model.opt.timestep = self.dt

        # register control loop to trigger at each timestep
        # mj.set_mjcb_control(self.controller_callback)

        self.robot = InvPenMotor(self._args, self._data, self._model)

        print(self.robot.q)

        self.a_dim = 1
        self.a_max = 3
        # self.a_max = 10
        self.agent = TD3(
            sim=self,
            robot=self.robot,
            args=self._args,
            o_dim=o(self._args, self.robot).size,
            a_dim=self.a_dim,
            a_max=self.a_max,
        )

        train(
            args=self._args,
            learning_algo=self.agent,
            robot=self.robot,
            lock=self._lock,
        )

    def keyboard_callback(self, key) -> None:
        """
        Method for the keyboard callback. This method should not be called explicitly.

        Parameters:
        - key: Keyboard input.

        Returns:
        - None.
        """
        if key == glfw.KEY_SPACE:
            pass
        if key == glfw.KEY_PERIOD:
            pass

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
            self.robot.step()

    def run(self) -> None:
        """
        Method for running the MuJoCo viewer main loop.

        Returns:
        - None.
        """
        with mj.viewer.launch_passive(
            model=self._model, data=self._data, key_callback=self.keyboard_callback
        ) as viewer:
            # load initial state
            mj.mj_step(self._model, self._data)

            # toggle site frame visualization.
            if self._args.show_site_frames:
                viewer.opt.frame = mj.mjtFrame.mjFRAME_SITE

            # set the size of the rendered coordinate frames
            self._model.stat.meansize = self._args.render_size

            while viewer.is_running():
                step_start = time.time()

                # Step the simulation.
                with self._lock:
                    mj.mj_step(self._model, self._data)

                viewer.sync()
                time_until_next_step = self.dt - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
