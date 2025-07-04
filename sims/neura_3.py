from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from dm_control import mjcf

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    RobotInfo,
    get_bodies_in_contact,
    get_contact_states,
)


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin]

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent
        # scene path

        scene = mj.MjSpec().from_file(str(_MJ_SIM / "scenes/empty.xml"))

        _XML_SCENE = Path(
            _MJ_SIM
            / "assets/neura_3/humanoid_models-devel-neura_4ne1_g3_V1/neura_4ne1_g3_V1/neura_4ne1_g3_V1_fixed.xml"
        )
        humanoid = mj.MjSpec().from_file(_XML_SCENE.as_posix())

        right_hand = mj.MjSpec().from_file(
            str(
                _MJ_SIM
                / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2R_new.xml"
            )
        )
        left_hand = mj.MjSpec().from_file(
            str(
                _MJ_SIM
                / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2L_new.xml"
            )
        )

        for b in humanoid.bodies:
            b: mj.MjsBody = b
            print(b.name)
            if b.name == "right_attachment":
                f = b.add_frame(pos=[-0.02, 0, 0])
                f.attach_body(right_hand.worldbody.first_body())
            if b.name == "left_attachment":
                f = b.add_frame(pos=[-0.02, 0, 0])
                f.attach_body(left_hand.worldbody.first_body())

        world_frame = scene.worldbody.add_frame()

        world_frame.attach_body(humanoid.worldbody.first_body())

        # wrist_right = humanoid.body("right_attachment")
        # wrist_left = scene.body("left_wrist_y")
        # pelvis = scene.body("pelvis")
        # torso = scene.body("torso")

        # Attach frames at the arm positions
        # wrist_right_frame = wrist_right.add_frame()
        # wrist_right_frame = wrist_right.add_frame(pos=wrist_right.pos)
        # wrist_left_frame = wrist_left.add_frame(pos=wrist_left.pos)

        # Remove the arms
        # scene.delete(arm_left)
        # scene.delete(arm_right)

        # Add new legs
        # wrist_right_frame.attach_body(right_hand.worldbody.first_body())
        # wrist_left_frame.attach_body(left_hand.worldbody.first_body())

        # prop = scene.worldbody.add("body", name="prop", pos="0 0 0.13")
        # prop.add("freejoint")
        # prop.add("geom", name="prop", type="sphere", size="0.1")

        # scene.excludes.append(body1="")

        m = scene.compile()
        # m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        # d.joint("right_shoulder_z").qpos = 1.57

        # d.joint("right_index_1_joint").qpos = 0
        # d.joint("right_index_2_joint").qpos = 0
        # d.joint("right_middle_1_joint").qpos = 0
        # d.joint("right_middle_2_joint").qpos = 0
        # d.joint("right_ring_1_joint").qpos = 0
        # d.joint("right_ring_2_joint").qpos = 0
        # d.joint("right_little_1_joint").qpos = 0
        # d.joint("right_little_2_joint").qpos = 0

        return m, d

    def spin(self, ss: SimSync):
        while True:
            # self.data.qpos = self.model.qpos0

            ss.step()

            # <contact>
            #       <exclude body1='RH56DFTP_2L' body2='left_thumb_1' />
            # input()
            # bic = get_bodies_in_contact(self.data, self.model)
            # for b1, b2 in bic:
            #     print(f"<exclude body1='{b1}' body2='{b2}' />")
            # input()
            # exit()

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
    sim.run()
