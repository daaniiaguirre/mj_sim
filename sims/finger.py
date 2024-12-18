from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf

from sims import BaseSim
from sims.base_sim import SimSync


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.tasks = [self.spin]
        # self.tasks = [self.spin, self.log]

        self.start = False

        self.db = {
            "ctrl_J0": [],
            "j1": [],
            "j2": [],
            "t": [],
        }

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        print(scene.visual.all_children()[0].azimuth)
        scene.visual.all_children()[0].azimuth = -20
        scene.visual.all_children()[0].elevation = -1
        print(scene.visual.all_children()[0].azimuth)
        a = scene.visual.find("geom", "floor")
        # quit()
        print(a)

        # a = scene.find("geom", identifier="floor")
        # del a

        # Load finger asset
        _XML_FINGER = Path(_HERE / "assets/shadow_hand/finger.xml")
        finger = mjcf.from_path(_XML_FINGER)
        scene.attach(finger)

        # prop
        prop = scene.worldbody.add(
            "body", name="prop", pos=" 0.015 -0.04 0.1", euler="0 1.57 0"
        )
        prop.add("geom", name="prop", type="cylinder", size="0.01 0.02")
        prop.add(
            "geom",
            name="prop_dir",
            type="cylinder",
            size="0.001 0.01",
            pos="0 0 0.02",
            euler="0 1.57 0",
            rgba="1 0 0 1",
            mass="0",
        )
        prop.add("joint", name="revolute")

        # m = mj.MjModel.from_xml_string(XML)
        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        set_ctrl = True
        while True:
            if self.data.time < 5:
                pass
            # else:
            #     self.start = True
            #     self.data.actuator("finger/rh_A_MFJ0").ctrl = np.pi
            #     set_ctrl = False
            # if self.data.time > 10 and False:
            #     with open("data/coupling/data.json", "w") as f:
            #         json.dump(self.db, f)
            #     print("done sampling")
            #     quit()
            ss.step()

    def log(self, ss: SimSync):
        while True:
            self.db["ctrl_J0"].append(self.data.actuator("finger/rh_A_MFJ0").ctrl[0])
            self.db["q_J1"].append(self.data.joint("finger/rh_MFJ1").qpos[0])
            self.db["q_J2"].append(self.data.joint("finger/rh_MFJ2").qpos[0])
            self.db["t"].append(self.data.time)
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
