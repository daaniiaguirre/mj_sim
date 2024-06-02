import queue
import time
from threading import Lock

import glfw
import mujoco as mj
import mujoco.viewer

from robots.ur5e import UR5e
from sensors.camera import Camera
from utils.mj import get_mj_data, get_mj_model


class MjSim:
    def __init__(self, args) -> None:
        self._args = args
        self._scene_path = self._args.scene_path
        self._model = get_mj_model(scene_path=self._scene_path)
        self._data = get_mj_data(self._model)
        self.frequency = 500.0
        self.dt = 1 / self.frequency
        self._model.opt.timestep = self.dt

        # lock to set state
        self._lock = Lock()

        # UR5e robot interface
        self.ur5e = UR5e(args, self._data, self._model)

        # camera in scene
        self.cam = Camera(self._args, self._model, self._data, "cam")

        # register control loop to trigger at each timestep
        mj.set_mjcb_control(self.controller_callback)

        self.ur5e.dmp.load("docs/demonstration.csv")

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
            self.ur5e.set_ee_pose(T=self.ur5e.fk(self.home))
            print(self.ur5e.fk(self.home), self.ur5e.ctrl)
            # self.ur5e.set_ee_pose(T=self.ur5e.fk(self.ur5e.q) @ sm.SE3.Tz(0.4))
            print("UR5e force/torque measurement: ", self.ur5e.w)

            # self.ur5e.move_j(q=np.array([0, -1.5708, -1.5708, -1.5708, 1.5708, 0]), velocity=1.05, acceleration=1.4)
            # self.ur5e.move_l(T=self.ur5e.fk(self.ur5e.q) @ sm.SE3.Tz(0.25), velocity=0.05, acceleration=1.2)

        elif key == glfw.KEY_PERIOD:
            print("Shoot! I just took a picture")
            self.cam.shoot()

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
        if not self._args.manual_ctrl:
            self.ur5e.step()

    def run(self) -> None:
        """
        Method for running the MuJoCo viewer main loop.

        Returns:
        - None.
        """
        # in order to enable camera rendering in main thread, queue the key events
        key_queue = queue.Queue()

        with mj.viewer.launch_passive(
            model=self._model,
            data=self._data,
            key_callback=lambda key: key_queue.put(key),
        ) as viewer:
            self.cam._renderer.render()

            # toggle site frame visualization.
            if self._args.show_site_frames:
                viewer.opt.frame = mj.mjtFrame.mjFRAME_SITE

            while viewer.is_running():
                step_start = time.time()

                while not key_queue.empty():
                    self.keyboard_callback(key_queue.get())

                # step the simulation.
                mj.mj_step(self._model, self._data)
                viewer.sync()

                time_until_next_step = self.dt - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
