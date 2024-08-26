import queue
import time
from threading import Lock

import glfw
import mujoco as mj
import mujoco.viewer
import spatialmath as sm

from robots.ur_robot import URRobot
from sensors import Camera
from utils.mj import attach, get_mj_data, get_mj_model


class MjSim:
    def __init__(self, args) -> None:
        """
        Initialize the MjSim class with the given arguments.

        This constructor sets up the MuJoCo simulation environment, including loading the model,
        creating the robot interface, and initializing the camera. It also registers the control
        loop callback and attaches the robot's tool to the flange.

        Parameters
        ----------
        args : argparse.Namespace
            The arguments used to configure the simulation, typically passed from a command-line interface.

        Returns
        ----------
        None
        """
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

        attach(
            self._data,
            self._model,
            "attach",
            "flange_tool",
            self.ur5e.T_world_base @ self.ur5e.get_ee_pose(),
        )

    def keyboard_callback(self, key) -> None:
        """
        Handle keyboard input during the simulation.

        This method is triggered by keyboard events during the MuJoCo simulation.
        Depending on the key pressed, it can move the robot, print force/torque measurements,
        or capture an image from the camera.

        Parameters
        ----------
        key : int
            The key code representing the keyboard input.

        Returns
        ----------
        None
        """
        if key == glfw.KEY_SPACE:
            print("Hello, MuJoCo engineer!")
            self.ur5e.move_l(self.ur5e.get_ee_pose() @ sm.SE3.Tz(0.2))

        elif key == glfw.KEY_PERIOD:
            print("UR5e force/torque measurement: ", self.ur5e.w)

        elif key == glfw.KEY_COMMA:
            print("Shoot! I just took a picture")
            self.cam.shoot()

    def control_loop(self) -> None:
        """
        Executes the robot's control logic at each simulation timestep.

        This method is called during every timestep of the MuJoCo simulation to manage the robot's
        behavior. If manual control mode is disabled, it invokes the robot's control step to
        automatically update the robot's state and perform the necessary actions.

        Returns
        -------
        None
        """

        if not self._args.manual_ctrl:
            self.ur5e.step()

    def run(self) -> None:
        """
        Run the main simulation loop with the MuJoCo viewer.

        This method starts the MuJoCo viewer, manages keyboard events, synchronizes the viewer
        with the simulation, and controls the timing of each simulation step. It also renders
        the camera view if the camera is enabled.

        Returns
        ----------
        None
        """
        
        if self._args.headless:
            print("Running MuJoCo Headless...")
            while True:
                mj.mj_step(self._model, self._data)
                self.control_loop()
        
        # in order to enable camera rendering in main thread, queue the key events
        key_queue = queue.Queue()

        with mj.viewer.launch_passive(
            model=self._model,
            data=self._data,
            key_callback=lambda key: key_queue.put(key),
        ) as viewer:
            if hasattr(self, "cam"):
                self.cam._renderer.render()

            # toggle site frame visualization.
            if self._args.show_site_frames:
                viewer.opt.frame = mj.mjtFrame.mjFRAME_SITE

            while viewer.is_running():
                step_start = time.time()

                while not key_queue.empty():
                    self.keyboard_callback(key_queue.get())

                # step simulation one time step
                mj.mj_step(self._model, self._data)
                
                # call control loop
                self.control_loop()
                
                viewer.sync()

                time_until_next_step = self.dt - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
