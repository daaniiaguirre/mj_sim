import argparse
import logging
import sys
from threading import Lock

import glfw
import mujoco as mj
import spatialmath as sm

from robots.ur_robot import URRobot
from sims import BaseSim
from utils.helpers import Bool

# from sensors.camera import Camera
from utils.mj import (
    attach,
    get_mj_data,
    get_mj_model,
)


class MjSim(BaseSim):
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

        # lock to set state
        self._lock = Lock()

        # UR5e robot interface
        self.ur5e = URRobot(self._data, self._model, robot_type=URRobot.Type.UR5e)

        # camera in scene
        # self.cam = Camera(self._args, self._model, self._data, "cam")

        attach(
            self._data,
            self._model,
            "attach",
            "flange_tool",
            self.ur5e.T_world_base @ self.ur5e.get_ee_pose(),
        )

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int) -> None:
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
        if key is glfw.KEY_SPACE:
            print("Hello, MuJoCo engineer!")
            self.ur5e.move_l(self.ur5e.get_ee_pose() @ sm.SE3.Tz(0.2))

        elif key is glfw.KEY_PERIOD:
            print("UR5e force/torque measurement: ", self.ur5e.w)

        elif key is glfw.KEY_COMMA:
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


_logger = logging.getLogger("mj_sim")


def setup_logging(loglevel):
    """Setup basic logging

    Args:
      loglevel (int): minimum loglevel for emitting messages
    """
    logformat = "[%(asctime)s] %(levelname)s: %(message)s"
    logging.basicConfig(
        level=loglevel, stream=sys.stdout, format=logformat, datefmt="%Y-%m-%d %H:%M:%S"
    )


def main():
    parser = argparse.ArgumentParser(
        description="MuJoCo simulation of manipulators and controllers."
    )

    parser.add_argument(
        "--scene_path",
        type=str,
        default="scenes/scene.xml",
        help="Path to the XML file defining the simulation scene.",
    )
    parser.add_argument(
        "--show_site_frames",
        type=Bool,
        default=True,
        help="Boolean flag to display the site frames in the simulation.",
    )
    parser.add_argument(
        "--gravity_comp",
        type=Bool,
        default=True,
        help="Boolean flag to enable gravity compensation.",
    )
    parser.add_argument(
        "--manual_ctrl",
        type=Bool,
        default=False,
        help="Boolean flag to enable manual control in the simulation.",
    )
    parser.add_argument(
        "--render_size",
        type=float,
        default=0.1,
        help="Size of the rendered site axes in the scene.",
    )
    parser.add_argument(
        "--state0", type=str, default="home", help="Initial state of the simulation."
    )
    parser.add_argument(
        "--cam_width",
        type=int,
        default=640,
        help="Width of the camera view in the simulation.",
    )
    parser.add_argument(
        "--cam_height",
        type=int,
        default=480,
        help="Height of the camera view in the simulation.",
    )
    parser.add_argument(
        "--headless",
        type=Bool,
        default=False,
        help="Run the simulation in headless mode. If set to True, the simulation will run without rendering a visual display. This is useful for running simulations on servers or environments without a graphical interface.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        dest="loglevel",
        help="set loglevel to INFO",
        action="store_const",
        const=logging.INFO,
    )

    args, _ = parser.parse_known_args()

    # set the default log level to INFO
    _logger.setLevel(logging.INFO)
    setup_logging(args.loglevel)

    _logger.info(" > Loaded configuration:")
    for key, value in vars(args).items():
        _logger.info(f"\t{key:30}{value}")

    sim = MjSim(args)
    sim.run()


if __name__ == "__main__":
    main()
