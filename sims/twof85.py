from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf

from robots.twof85 import Twof85
from sensors.gelsight_mini.gelsight_mini import GelSightMini
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import load_keyframe


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.twof85 = Twof85(self._model, self._data)

        self.gs_l = GelSightMini(
            self.model, self.data, cam_name="robotiq_2f85-gs/left/gelsight_mini"
        )

        self.tasks = [self.spin]

        load_keyframe(self.model, self.data, "unnamed_model/s0", self.keyframe_path)

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent

        # create keyframe file
        self.keyframe_path = Path(_HERE, "keyframes", Path(__file__).stem + ".xml")

        # Ensure the parent directory exists
        self.keyframe_path.parent.mkdir(parents=True, exist_ok=True)

        # Create an empty file if it doesn't exist
        if not self.keyframe_path.exists():
            self.keyframe_path.touch()
            # Define the XML content you want to append
            xml_content = """
            <mujoco>
            </mujoco>
            """
            # Open the file in append mode and write the XML content
            with open(self.keyframe_path, "a") as file:
                file.write(xml_content)

        else:
            # find keyframes file and load in
            keyframe = mjcf.from_path(self.keyframe_path)

        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        scene.attach(keyframe)

        # 2f85 path
        _XML_2F85 = Path(_HERE / "assets/robotiq_2f85/2f85-gs.xml")
        twof85 = mjcf.from_path(_XML_2F85)

        mocap_body = scene.worldbody.add(
            "body",
            name="mocap",
            pos="0 0 1",
            mocap="true",
        )
        mocap_body.add(
            "geom", type="box", size="0.01 0.01 0.01", contype="0", conaffinity="0"
        )
        mocap_site = mocap_body.add("site")

        mocap_site.attach(twof85)

        # rgmc practice board
        _XML_BOARD = Path(_HERE / "assets/rgmc_practice_task_board_2020/task_board.xml")
        board = mjcf.from_path(_XML_BOARD)
        scene.attach(board)

        # table
        _XML_TABLE = Path(_HERE / "assets/props/flexcell_top.xml")
        table = mjcf.from_path(_XML_TABLE)
        scene.attach(table)

        # cable
        _XML_CABLE = Path(_HERE / "assets/props/cable.xml")
        cable = mjcf.from_path(_XML_CABLE)
        usb_clamp = board.find("site", "usb_clamp")
        usb_clamp.attach(cable)

        # gelsight mini 1 and 2
        _XML_GS_MINI = Path(_HERE / "assets/gelsight_mini/gelsight_mini.xml")
        gs_left = mjcf.from_path(_XML_GS_MINI)
        gs_left.model = "left"
        gs_l_body = gs_left.find("body", "gelsight_mini")
        gs_l_body.euler = [1.57, 0, 0.3]
        gs_right = mjcf.from_path(_XML_GS_MINI)
        gs_right.model = "right"
        gs_r_body = gs_right.find("body", "gelsight_mini")
        gs_r_body.euler = [1.57, 0, 0.3]

        twof85_left_attach_site = twof85.find("site", "left_attachment_site")
        twof85_right_attach_site = twof85.find("site", "right_attachment_site")

        twof85_left_attach_site.attach(gs_left)
        twof85_right_attach_site.attach(gs_right)

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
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
    sim.run()
