from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from dm_control import mjcf

from robots import InspireHand
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    ObjType,
    get_bodies_in_contact,
    get_geoms_in_contact,
    get_pose,
)


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.ih_r = InspireHand(self.model, self.data, type=InspireHand.Type.RIGHT)
        self.ih_l = InspireHand(self.model, self.data, type=InspireHand.Type.LEFT)

        self.tasks = [self.spin]

    def init(self):
        # Root path
        _MJ_SIM = Path(__file__).parent.parent

        # Scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # Set solver parameters
        # scene.option.o_solref = [0.00000001, 4]

        # Load shadow hands
        _XML_INSPIRE_HAND_RIGHT = Path(_MJ_SIM / "assets/inspire_hand/rh.xml")
        _XML_INSPIRE_HAND_LEFT = Path(
            _MJ_SIM / "assets/inspire_hand/inspire_hand_left.xml"
        )

        inspire_hand_right = mjcf.from_path(_XML_INSPIRE_HAND_RIGHT)
        inspire_hand_left = mjcf.from_path(_XML_INSPIRE_HAND_LEFT)

        # Attach to scene
        right_hand = scene.attach(inspire_hand_right)
        left_hand = scene.attach(inspire_hand_left)

        # Get palm frames (now children of wrist)
        right_palm = inspire_hand_right.find("body", "rh_palm")
        left_palm = inspire_hand_left.find("body", "lh_palm")

        right_hand.pos = [-0.5, -0.3, 0.3]
        left_hand.pos = [-0.5, 0.3, 0.3]
        del right_hand.quat
        del left_hand.quat
        right_hand.euler = [3.14, 0, 1.57]
        left_hand.euler = [0, 0, -1.57]
        # right_hand.axisangle = [1, 0, 0, np.pi]
        # left_hand.axisangle = [1, 0, 0, np.pi]

        # Add free joints
        right_hand.add("freejoint")
        left_hand.add("freejoint")

        # Create mocap bodies
        right_mocap = scene.worldbody.add(
            "body",
            name="right_mocap",
            mocap="true",
            pos=right_hand.pos,
        ).add(
            "geom",
            name="right_mocap",
            type="box",
            size=f"{0.05 / 2} {0.05 / 2} {0.05 / 2}",
            contype="0",
            conaffinity="0",
        )

        left_mocap = scene.worldbody.add(
            "body",
            name="left_mocap",
            mocap="true",
            pos=left_hand.pos,
        ).add(
            "geom",
            name="left_mocap",
            type="box",
            size=f"{0.05 / 2} {0.05 / 2} {0.05 / 2}",
            contype="0",
            conaffinity="0",
        )

        # Add weld constraints
        scene.equality.add(
            "weld",
            name="weld_right_mocap",
            body1="right_mocap",
            body2=f"{inspire_hand_right.model}/R_hand_base_link",
            solref="0.00000001 1",
        )

        scene.equality.add(
            "weld",
            name="weld_left_mocap",
            body1="left_mocap",
            body2=f"{inspire_hand_left.model}/L_hand_base_link",
            solref="0.00000001 1",
        )

        # add props:
        # <body name="box" pos="-0.2 -0.15 0.1">
        #     <geom name="box_geom" type="box" size="0.025 0.025 0.025" solref="0.000001 1" />
        #     <!-- <freejoint/> -->
        # </body>
        # <body name="base" pos="-0.2 0.15 0">
        #     <!-- <freejoint /> -->
        #     <geom type="box" size="0.075 0.075 0.005"  pos="0 0 0.01"/>
        #     <geom type="box" size="0.00625 0.075 0.01" pos="-0.06875 0 0.025" />
        #     <geom type="box" size="0.00625 0.075 0.01" pos="0.06875 0 0.025" />
        #     <geom type="box" size="0.075 0.00625 0.01" pos="0 -0.06875 0.025" />
        #     <geom type="box" size="0.075 0.00625 0.01" pos="0 0.06875 0.025" />
        # </body>
        box = scene.worldbody.add("body", name="box", pos="-0.2 -0.15 0.1")
        box.add("geom", name="box_geom", type="box", size="0.025 0.025 0.025")
        box.add("freejoint")

        base = scene.worldbody.add("body", name="base", pos="-0.2 0.15 0")
        base.add("geom", type="box", size="0.075 0.075 0.005", pos="0 0 0.01")
        base.add("geom", type="box", size="0.00625 0.075 0.01", pos="-0.06875 0 0.025")
        base.add("geom", type="box", size="0.00625 0.075 0.01", pos="0.06875 0 0.025")
        base.add("geom", type="box", size="0.075 0.00625 0.01", pos="0 -0.06875 0.025")
        base.add("geom", type="box", size="0.075 0.00625 0.01", pos="0 0.06875 0.025")

        # table - all measurements in m
        table_height = 0.865
        table_length = 1.20
        table_width = 0.80
        table_com_x = 2.10 - table_width / 2
        table_com_y = 1.64 - table_length / 2
        table_com_z = table_height / 2
        table = scene.worldbody.add(
            "body", name="table", pos=f"{table_com_x} {-table_com_y} {table_com_z}"
        )
        table.add(
            "geom",
            type="box",
            size=f"{table_width / 2} {table_length / 2} {table_height / 2}",
        )

        # Create model and data
        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # Step once to compute poses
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
            print(get_pose(self.model, self.data, "left_mocap", ObjType.BODY))
            print(
                get_pose(
                    self.model, self.data, "left_shadow_hand/lh_palm", ObjType.BODY
                )
            )

        if key is glfw.KEY_PERIOD:
            print(get_geoms_in_contact(self.data, self.model))
            print(get_bodies_in_contact(self.data, self.model))
            # quit()


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
