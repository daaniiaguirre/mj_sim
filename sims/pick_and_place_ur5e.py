import argparse
import logging
import sys
from pathlib import Path
from threading import Lock
from typing import Tuple

import glfw
import mujoco as mj
import spatialmath as sm
from dm_control import mjcf

from ctrl.opspace.opspace import OpSpace
from robots import TwoF85
from robots.ur_robot import URRobot
from sims import BaseSim
from sims.base_sim import SimSync, sleep
from utils.mj import ObjType, get_pose
from utils.sm import make_tf


class MjSim(BaseSim):
    def __init__(self) -> None:
        super().__init__()

        self._model, self._data = self.init()

        # lock to set state
        self._lock = Lock()

        # UR5e robot interface
        self.ur5e = URRobot(self._model, self._data, robot_type=URRobot.Type.UR5e)

        self.twof85 = TwoF85(self.model, self.data)

        # set robot in q0
        q0 = [2.8, -1.5708, 1.5708, -1.5708, -1.5708, 0]
        for i, jn in enumerate(self.ur5e.info.joint_names):
            self.data.joint(jn).qpos = q0[i]

        # give the robot the opspace controller
        self.ur5e.controller = OpSpace(self.ur5e)

        # self.tasks = [self.move]
        self.threads = [self.move, self.spin]

    def init(self) -> Tuple[mj.MjModel, mj.MjData]:
        # root
        _MJ_SIM = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # get ur5e
        _XML_UR5E = Path(_MJ_SIM / "assets/universal_robots_ur5e/ur5e.xml")
        ur5e = mjcf.from_path(_XML_UR5E)

        # since we need more joints than the ur has for this scene, we need to remove the keyframe
        del ur5e.keyframe

        ur5e_base = ur5e.worldbody.find("body", "base")
        ur5e_base.pos = [
            0.22331901,
            0.37537452,
            0.08791326,
        ]  # from hand to table calibration
        ur5e_base.quat = [
            -0.19858483999999996,
            -0.00311175,
            0.0012299899999999998,
            0.98007799,
        ]  # from hand to table calibration

        # Get the actuator root element
        actuator_root = ur5e.actuator

        names_and_joints = []
        # save all the actuator names, joints they link to and classes
        for general_actuator in actuator_root.all_children():
            names_and_joints.append(
                (
                    general_actuator.name,
                    general_actuator.joint.name,
                    general_actuator.dclass.dclass
                    if not isinstance(general_actuator.dclass, list)
                    else general_actuator.dclass[0].dclass,
                )
            )

        # remove all the general actuators
        for general_actuator in actuator_root.all_children():
            actuator_root.remove(general_actuator)

        # List of actuators (motors) with their control ranges (-tau_max, tau_max)
        # https://www.universal-robots.com/articles/ur/robot-care-maintenance/max-joint-torques-cb3-and-e-series/
        actuator_config: dict = {
            "shoulder_pan": {"ctrlrange": "-150 150"},
            "shoulder_lift": {"ctrlrange": "-150 150"},
            "elbow": {"ctrlrange": "-150 150"},
            "wrist_1": {"ctrlrange": "-28 28"},
            "wrist_2": {"ctrlrange": "-28 28"},
            "wrist_3": {"ctrlrange": "-28 28"},
        }

        # create position actuators instead
        for name, joint, dclass in names_and_joints:
            # Create a new position actuator with kp and kv
            actuator_root.add(
                "motor",
                name=name,
                joint=joint,
                dclass=dclass,
                ctrlrange=actuator_config[name]["ctrlrange"],
            )

        scene.attach(ur5e)

        _XML_2F85 = Path(_MJ_SIM / "assets" / "robotiq_2f85" / "2f85.xml")
        twof85 = mjcf.from_path(_XML_2F85)
        # get tcp site in ur
        ur5e_attachment_site = ur5e.worldbody.find("site", "attachment_site")

        ur5e_attachment_site.attach(twof85)

        # spawn props
        def _spawn_prop(rgba: str, indx: int):
            prop_body = scene.worldbody.add(
                "body", name=f"prop_{indx}", pos=f"0.7 0.{indx * 2 + 1} 0.1"
            )
            prop_body.add(
                "geom",
                name=f"prop_{indx}",
                type="box",
                size="0.02 0.02 0.02",
                rgba=f"{rgba}",
                solref="0.00000001 1",
            )
            prop_body.add("freejoint")

        colors = ["1 0 0 1", "0 1 0 1", "0 0 1 1"]
        for i, color in enumerate(colors):
            _spawn_prop(color, i)

        # spawn the table
        table = mjcf.from_path(_MJ_SIM / "assets/props/flexcell_top.xml")
        scene.attach(table)

        # spawn the mounting plate
        mounting_plate = mjcf.from_path(_MJ_SIM / "assets/props/mounting_plate.xml")
        scene.attach(mounting_plate)

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def move(self, ss: SimSync):
        T_base_ee = self.ur5e.get_ee_pose()

        T_w_base = get_pose(
            self.model, self.data, self.ur5e.info.body_ids[0], ObjType.BODY
        )

        def pick_up(prop_name: str) -> None:
            _T_prop = get_pose(self.model, self.data, prop_name, ObjType.BODY)
            _T_approach_1 = T_w_base.inv() @ _T_prop @ sm.SE3.Tz(0.30)
            _T_approach_2 = T_w_base.inv() @ _T_prop @ sm.SE3.Tz(0.16)
            _T_1 = make_tf(pos=_T_approach_1.t, ori=T_base_ee.R)
            _T_2 = make_tf(pos=_T_approach_2.t, ori=T_base_ee.R)
            self.ur5e.move_l(_T_1, ss)
            self.ur5e.move_l(_T_2, ss)
            self.twof85.move_ctrl(250, ss)
            self.ur5e.move_l(_T_1, ss)

        def place(prop_name: str) -> None:
            _T_prop = get_pose(self.model, self.data, prop_name, ObjType.BODY)
            _T_approach_1 = T_w_base.inv() @ _T_prop @ sm.SE3.Tz(0.23)
            _T_1 = make_tf(pos=_T_approach_1.t, ori=T_base_ee.R)
            self.ur5e.move_l(_T_1, ss)
            sleep(0.5, ss, self.model)
            self.twof85.move_ctrl(0, ss)

        self.twof85.move_ctrl(0, ss)
        pick_up("prop_0")
        place("prop_1")
        pick_up("prop_2")
        place("prop_0")

        while True:
            ss.step()

    def spin(self, ss: SimSync):
        while True:
            tau = self.ur5e.controller.step()
            self.ur5e.set_ctrl(tau)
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

    sim = MjSim()
    sim.run()


if __name__ == "__main__":
    main()
