import queue
import time
from threading import Lock

import glfw
import mujoco as mj
import mujoco.viewer
import spatialmath as sm

from robots.ur_robot import URRobot
from sensors.camera import Camera
from utils.mj import attach, get_geom_distance, get_mj_data, get_mj_model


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
        self.ur5e = URRobot(args, self._data, self._model, robot_type=URRobot.Type.UR5e)

        # camera in scene
        self.cam = Camera(self._args, self._model, self._data, "cam")

        # register control loop to trigger at each timestep
        mj.set_mjcb_control(self.controller_callback)

        attach(
            self._data,
            self._model,
            "attach",
            "flange_tool",
            self.ur5e.T_world_base @ self.ur5e.get_ee_pose(),
        )

        self.flag = False
        self.data = {"data": []}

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
            self.ur5e.move_l(self.ur5e.get_ee_pose() @ sm.SE3.Tz(0.2))

        elif key == glfw.KEY_PERIOD:
            print("UR5e force/torque measurement: ", self.ur5e.w)

            ee_pose = self.ur5e.T_world_base @ self.ur5e.get_ee_pose() @ sm.SE3.Tx(0.3)
            self.ur5e.move_l(self.ur5e.T_world_base.inv() @ ee_pose)

            # q_current = self.ur5e.q
            # T_current = self.ur5e.T_world_base @ self.ur5e.get_ee_pose()

            # print("q_current", q_current)
            # print("T_current", T_current)
            # from utils.mj import get_geom_pose

            # T_target = get_geom_pose(self._data, "target")
            # print("T_target", T_target)
            # print("q_target", self.ur5e.ik(T_target))

        elif key == glfw.KEY_COMMA:
            self.flag = True
            ee_pose = self.ur5e.T_world_base @ self.ur5e.get_ee_pose() @ sm.SE3.Tx(-0.6)
            self.ur5e.move_l(self.ur5e.T_world_base.inv() @ ee_pose)
            # print("Shoot! I just took a picture")
            # self.cam.shoot()
        elif key == glfw.KEY_M:
            pass
            # import json

            # with open("data.json", "w") as f:
            #     json.dump(self.data, f)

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
            if self.flag:
                self.data["data"].append(
                    get_geom_distance(
                        self._data, self._model, "target", "flange_tool_base"
                    )[0]
                )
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
