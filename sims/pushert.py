from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from dm_control import mjcf

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import ObjType, RobotInfo, get_contact_states, name2id


def px_to_m(num_pixels: int) -> int:
    return num_pixels / 1000


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.data.joint("agent_x").qpos = -0.1
        self.data.joint("agent_y").qpos = -0.1

        self._model.vis.global_.cameraid = name2id(
            self.model, "cam", obj_type=ObjType.CAMERA
        )
        self.threads = [self.spin]

    def init(self) -> tuple[mj.MjModel, mj.MjData]:
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")

        scene = mj.MjSpec.from_file(str(_XML_SCENE))

        agent_size = 15  # pixels
        T_horizontal_bar_size = (120, 30)  # pixels
        T_vertical_stem_size = (30, 120)  # pixels
        world_boundary = (512, 512)  # px

        transl_joint_range = [
            -px_to_m(world_boundary[0]) / 2,
            px_to_m(world_boundary[0]) / 2,
        ]

        T_body = scene.worldbody.add_body(
            name="T", pos=[0, 0, px_to_m(T_horizontal_bar_size[1])]
        )
        T_body.add_geom(
            name="stem",
            size=[
                px_to_m(T_vertical_stem_size[0]),
                px_to_m(T_vertical_stem_size[1]) - px_to_m(T_vertical_stem_size[0]),
                px_to_m(T_vertical_stem_size[0]),
            ],
            type=mj.mjtGeom.mjGEOM_BOX,
        )
        T_body.add_geom(
            name="bar",
            pos=[0, px_to_m(T_vertical_stem_size[1]), 0],
            size=[
                px_to_m(T_horizontal_bar_size[0]),
                px_to_m(T_horizontal_bar_size[1]),
                px_to_m(T_horizontal_bar_size[1]),
            ],
            type=mj.mjtGeom.mjGEOM_BOX,
        )
        T_body.add_joint(
            name="T_x",
            type=mj.mjtJoint.mjJNT_SLIDE,
            range=transl_joint_range,
            limited=True,
            axis=[1, 0, 0],
        )
        T_body.add_joint(
            name="T_y",
            type=mj.mjtJoint.mjJNT_SLIDE,
            range=transl_joint_range,
            limited=True,
            axis=[0, 1, 0],
        )
        T_body.add_joint(
            name="T_rot",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 0, 1],
        )

        agent = scene.worldbody.add_body(
            name="agent", pos=[0, 0, px_to_m(T_vertical_stem_size[0])]
        )
        agent.add_geom(
            name="agent",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[px_to_m(agent_size), px_to_m(T_vertical_stem_size[0]), 0.1],
            solref=[0.0000000001, 1],
        )
        agent.add_joint(
            name="agent_x",
            type=mj.mjtJoint.mjJNT_SLIDE,
            range=transl_joint_range,
            limited=True,
            axis=[1, 0, 0],
        )
        agent.add_joint(
            name="agent_y",
            type=mj.mjtJoint.mjJNT_SLIDE,
            range=transl_joint_range,
            limited=True,
            axis=[0, 1, 0],
        )
        scene.add_actuator(
            name="agent_x",
            target="agent_x",
            ctrlrange=transl_joint_range,
            trntype=mj.mjtTrn.mjTRN_JOINT,
        ).set_to_position(kp=1000, kv=1000)

        scene.add_actuator(
            name="agent_y",
            target="agent_y",
            ctrlrange=transl_joint_range,
            trntype=mj.mjtTrn.mjTRN_JOINT,
        ).set_to_position(kp=1000, kv=1000)
        scene.worldbody.add_camera(
            name="cam",
            # orthographic=True,
            pos=[0, 0, 1],
            euler=[0, 0, 0],
        )

        scene.visual.global_.cameraid = 1

        m = scene.compile()

        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            ss.step()

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("You pressed space...")


if __name__ == "__main__":
    sim = MjSim()
    sim.run(show_left_ui=False, show_right_ui=False)
