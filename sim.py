import queue
import time
from threading import Lock

import glfw
import mujoco as mj
import mujoco.viewer
import spatialmath as sm

from robots import Twof85, UR5e
from sensors.camera import Camera
from utils.mj import attach, eq_id2name, get_geoms_in_contact, get_mj_data, get_mj_model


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
        self.ur5e = UR5e(self._args, self._data, self._model)

        # 2f85
        self.twof85 = Twof85(self._args, self._data, self._model)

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
            self.ur5e.move_l(self.ur5e.fk(self.ur5e.q) @ sm.SE3.Tz(0.2))
            print("UR5e force/torque measurement: ", self.ur5e.w)

        elif key == glfw.KEY_PERIOD:
            print("Shoot! I just took a picture")
            self.cam.shoot()

        elif key == glfw.KEY_COMMA:
            for i in range(self._model.neq):
                name = eq_id2name(self._model, i)
                if (name == "") or (name is None):
                    continue
                print(name)
                print(i, name, self._model.equality(name))
            pass
        elif key == glfw.KEY_M:
            attach(
                self._data,
                self._model,
                "attach",
                "2f85_free",
                self.ur5e.T_world_base @ self.ur5e.get_ee_pose(),
            )
            # for i in range(self._model.neq):
            #     name = eq_id2name(self._model, i)
            #     if (name == "") or (name is None):
            #         continue
            #     print(name)
            #     self._data.eq_active[i] = 0
            #     set_freejoint_pose(
            #         self._data,
            #         "2f85_free",
            #         self.ur5e.T_world_base @ self.ur5e.get_ee_pose(),
            #     )
            #     print(self._model.equality(name).data)
            #     import numpy as np

            #     self._model.equality(name).solref = np.array([0.02, 0.1])
            #     # self._model.equality(name).data = np.zeros_like(
            #     #     self._model.equality(name).data
            #     # )

            #     # data for solving the equality constraint

            #     array = np.array(
            #         [
            #             0.0,
            #             0.0,
            #             0.0,
            #             #
            #             0.0,
            #             0.0,
            #             0.0,
            #             # 1.38635535,
            #             # -0.05647142,
            #             # 0.36413374,
            #             1.0,
            #             0.0,
            #             0.0,
            #             0.0,
            #             # -0.69388953,
            #             # 0.69215006,
            #             # 0.13822035,
            #             # 0.14262103,
            #             #
            #             1.0,
            #         ]
            #     )
            #     self._model.equality(name).data = array
            #     # self._model.equality(name).data = np.zeros_like(array)
            #     self._model.equality(name).solimp = np.array(
            #         [0.99, 0.99, 0.001, 0.5, 1]
            #     )
            #     # self._model.equality(name).solimp = np.array([0.9, 0.95, 0.001, 0.5, 1])
            #     self._model.equality(name).solref = np.array([0.0001, 1])

            #     # solimp="1.0 1.0 1.0 1.0 5" solref="0.0001 2"
            #     self._data.eq_active[i] = 1
            #     print(self._model.equality(name))
        elif key == glfw.KEY_N:
            print(get_geoms_in_contact(self._data, self._model))
            print(self._model.exclude)
            for i in range(self._model.nexclude):
                print(i)
            # print(self._data.pair)
            # print(self._model.equality(name).data)
            # print(i, name, self._model.equality(name))
            # print(self._data.eq_active)
            # print(self._data.eq_active)

            # self._model.equality(name).active = False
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
