import queue
import time
from threading import Lock

import glfw
import mujoco as mj
import mujoco.viewer
import spatialmath as sm

from robots.ur5e import UR5e
from sensors.camera import Camera
from sensors.gelsight_mini.gelsight_mini import GelSightMini
from utils.mj import get_mj_data, get_mj_model, load_mj_state


class MjSim:
    def __init__(self, args) -> None:
        self._args = args
        self._scene_path = self._args.scene_path
        self._model = get_mj_model(scene_path=self._scene_path)
        self._data = get_mj_data(self._model)

        self.dt = 0.002
        self._model.opt.timestep = self.dt

        # lock to set state
        self._lock = Lock()

        # load the initial state of the simulation
        if self._args.state0 != "":
            load_mj_state(self._model, self._data, self._args.state0, lock=self._lock)

        # UR5e robot interface
        self.ur5e = UR5e(args, self._data, self._model)

        # camera in scene
        self.cam = Camera(self._args, self._model, self._data, "cam")

        self.gsm = GelSightMini(self._args, self._model, self._data, "gelsight_mini")

        # register control loop to trigger at each timestep
        mj.set_mjcb_control(self.controller_callback)

        print(self.ur5e.ctrl)
        # self.data = {
        #     "t": [],
        #     "target_x": [],
        #     "target_y": [],
        #     "target_z": [],
        #     "current_x": [],
        #     "current_y": [],
        #     "current_z": [],
        # }

        # demo = csvread("docs/test.csv")
        # self.ur5e.set_ee_pose(sm.SE3.Rz(np.pi) @ demo[0])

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
            self.ur5e.set_ee_pose(T=self.ur5e.fk(self.ur5e.q) @ sm.SE3.Tz(0.44))
            print("UR5e force/torque measurement: ", self.ur5e.w)
        elif key == glfw.KEY_PERIOD:
            print("Shoot! I just took a picture")
            self.cam.shoot()
        elif key == glfw.KEY_COMMA:
            print(self.ur5e.fk(self.ur5e.q))
            print(self.ur5e.controller.T_target)
            # print(self.ur5e.T_world_base @ self.ur5e.fk(self.ur5e.q))
            # self.ur5e.dmp.load("docs/test.csv")

            # print("start", demo[0].t)
            # print("end", demo[-1].t)
            # print(self.ur5e.T_world_base)
        elif key == glfw.KEY_M:
            import json

            with open("data.json", "w") as f:
                json.dump(self.data, f)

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
            # self.data["t"].append(self._data.time)
            # self.data["target_x"].append(
            #     (self.ur5e.T_world_base @ self.ur5e.controller.T_target).t[0]
            # )
            # self.data["target_y"].append(
            #     (self.ur5e.T_world_base @ self.ur5e.controller.T_target).t[1]
            # )
            # self.data["target_z"].append(
            #     (self.ur5e.T_world_base @ self.ur5e.controller.T_target).t[2]
            # )
            # self.data["current_x"].append(
            #     (self.ur5e.T_world_base @ self.ur5e.fk(self.ur5e.q)).t[0]
            # )
            # self.data["current_y"].append(
            #     (self.ur5e.T_world_base @ self.ur5e.fk(self.ur5e.q)).t[1]
            # )
            # self.data["current_z"].append(
            #     (self.ur5e.T_world_base @ self.ur5e.fk(self.ur5e.q)).t[2]
            # )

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
