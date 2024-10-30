import argparse
import logging
import sys
from threading import Lock

import glfw
import mujoco as mj
import spatialmath as sm

from robots.ur_robot import URRobot
from sims import BaseSim
from sims.base_sim import SimSync

# from sensors.camera import Camera
from utils.mj import attach, get_mj_data, get_mj_model


class MjSim(BaseSim):
    def __init__(self, scene_path: str) -> None:
        super().__init__()

        self._scene_path = scene_path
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
            "tcp",
            "flange_tool",
            "attach",
        )

        self.tasks = [self.move, self.log]

    def move(self, ss: SimSync):
        self.ur5e.move_l(sm.SE3.Tz(-0.46) @ self.ur5e.get_ee_pose(), ss)
        while True:
            self.ur5e.move_l(sm.SE3.Tz(0.1) @ self.ur5e.get_ee_pose(), ss)
            self.ur5e.move_l(sm.SE3.Tz(-0.1) @ self.ur5e.get_ee_pose(), ss)

    def log(self, ss: SimSync):
        while True:
            print("UR5e force/torque measurement: ", self.ur5e.w)
            ss.step()

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int) -> None:
        if key is glfw.KEY_SPACE:
            print("Hello, MuJoCo engineer!")
            self.ur5e.move_l(self.ur5e.get_ee_pose() @ sm.SE3.Tz(0.2))

        if key is glfw.KEY_PERIOD:
            print("UR5e force/torque measurement: ", self.ur5e.w)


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

    sim = MjSim(scene_path="scenes/control_ur5e.xml")
    sim.run()


if __name__ == "__main__":
    main()
