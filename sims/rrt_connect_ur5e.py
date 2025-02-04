import argparse
import copy
import logging
import sys
from pathlib import Path
from threading import Lock
from typing import Tuple

import glfw
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
import ompl.geometric as og
import spatialmath as sm
from dm_control import mjcf
from ompl.base._base import State

from robots.ur_robot import URRobot
from sims import BaseSim
from sims.base_sim import SimSync, sleep
from utils.mj import ObjType, get_contact_states, get_names
from utils.ompl import mk_plan


class MjSim(BaseSim):
    def __init__(self) -> None:
        super().__init__()

        self._model, self._data = self.init()

        # lock to set state
        self._lock = Lock()

        # UR5e robot interface
        self.ur5e = URRobot(self._model, self._data, robot_type=URRobot.Type.UR5e)

        self.data_plan = copy.deepcopy(self.data)

        print(self.data.qpos)
        print(self.data_plan.qpos)

        start = self.ur5e.q
        goal = self.ur5e.q + np.array([-np.pi, 0, 0, 0, 0, 0])

        success, self.plan = mk_plan(
            robot_info=self.ur5e.info,
            start=start,
            goal=goal,
            planner_type=og.RRTConnect,
            validity_check_fn=self.is_free,
            max_step_size=0.02,
            # max_step_size=0.01,
        )
        print(self.plan.shape)

        # plt.plot(self.plan[:, 0], label=f"{0}")
        # plt.plot(self.plan[:, 1], label=f"{1}")
        # plt.plot(self.plan[:, 2], label=f"{2}")
        # plt.plot(self.plan[:, 3], label=f"{3}")
        # plt.plot(self.plan[:, 4], label=f"{4}")
        # plt.plot(self.plan[:, 5], label=f"{5}")

        ts = np.array([self.ur5e.fk(q).t for q in self.plan])
        plt.plot(ts[:, 0], label="x")
        plt.plot(ts[:, 1], label="y")
        plt.plot(ts[:, 2], label="z")
        plt.legend()
        plt.show()

        self.tasks = [self.spin]

    def is_free(self, state: State):
        # convert into q for simplicity
        q = np.array([state[i] for i in range(self.ur5e.info.n_actuators)])

        # set ur5e joints to q
        for i, jid in enumerate(self.ur5e.info.joint_ids):
            self.data_plan.joint(jid).qpos = q[i]

        # compute kinematics
        mj.mj_step(self.model, self.data_plan)

        # compute contact states
        in_contact, css = get_contact_states(
            self.data_plan, self.model, self.ur5e.info.geom_ids
        )

        return not in_contact

    def init(self) -> Tuple[mj.MjModel, mj.MjData]:
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # get ur5e
        _XML_UR5E = Path(_HERE / "assets/universal_robots_ur5e/ur5e.xml")
        ur5e = mjcf.from_path(_XML_UR5E)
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
            "shoulder_pan": {"ctrlrange": f"-{np.pi} {np.pi}"},
            "shoulder_lift": {"ctrlrange": f"-{np.pi} {np.pi}"},
            "elbow": {"ctrlrange": f"-{np.pi} {np.pi}"},
            "wrist_1": {"ctrlrange": f"-{np.pi} {np.pi}"},
            "wrist_2": {"ctrlrange": f"-{np.pi} {np.pi}"},
            "wrist_3": {"ctrlrange": f"-{np.pi} {np.pi}"},
        }

        # create position actuators instead
        for name, joint, dclass in names_and_joints:
            # Create a new position actuator with kp and kv
            actuator_root.add(
                "position",
                name=name,
                joint=joint,
                dclass=dclass,
                kp="10000",
                kv="10000",
                ctrlrange=actuator_config[name]["ctrlrange"],
            )

        scene.attach(ur5e)

        # spawn flange tool
        flange_tool = mjcf.from_path(_HERE / "assets/props/flange_tool.xml")
        ur5e_attach_site = ur5e.find("site", "attachment_site")
        ur5e_attach_site.attach(flange_tool)

        # spawn the table
        table = mjcf.from_path(_HERE / "assets/props/flexcell_top.xml")
        scene.attach(table)

        # spawn the mounting plate
        mounting_plate = mjcf.from_path(_HERE / "assets/props/mounting_plate.xml")
        scene.attach(mounting_plate)

        # spawn obstacles
        obstacle_2 = scene.worldbody.add("body", name="obstacle_1", pos="0.8 0.1 0.5")
        obstacle_1_geom = obstacle_2.add(
            "geom",
            name="obstacle_1",
            type="box",
            size="0.3 0.1 0.3",
            rgba="0.8 0 0 0.8",
        )
        obstacle_2 = scene.worldbody.add("body", name="obstacle_2", pos="0.8 0.7 0.5")
        obstacle_2_geom = obstacle_2.add(
            "geom",
            name="obstacle_2",
            type="box",
            size="0.3 0.1 0.3",
            rgba="0.8 0 0 0.8",
        )

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        # get the init pose of the ur5e
        ur_joint_names = [jn for jn in get_names(m, ObjType.JOINT) if "ur5e" in jn]
        j0 = [2.8, -1.5708, 1.5708, -1.5708, -1.5708, 0]
        for i, jn in enumerate(ur_joint_names):
            d.joint(jn).qpos = j0[i]

        return m, d

    def spin(self, ss: SimSync):
        print(len(self.plan))

        for q in self.plan:
            self.ur5e.set_ctrl(q)
            sleep(0.1, ss, self.model)
            # for i, jid in enumerate(self.ur5e.info.joint_ids):
            #     self.data.joint(jid).qpos = q[i]
            #     self.ur5e.set_ctrl(self.plan[-1])
            # input()
            ss.step()

        self.ur5e.set_ctrl(self.plan[-1])
        while True:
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

    sim = MjSim()
    sim.run()


if __name__ == "__main__":
    main()
