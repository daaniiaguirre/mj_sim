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

        # Load Tendon asset
        _XML_TENDON = Path(_HERE / "assets/shadow_hand/finger.xml")
        tendon = mjcf.from_path(_XML_TENDON)
        scene.attach(tendon)

        # prop
        prop = scene.worldbody.add("body", name="prop", pos=" 0.015 -0.04 0.1")
        prop.add("geom", name="prop", type="box", size="0.02 0.02 0.02")

        # <hfield file="a.png" size="0.2 0.2 0.02 0.015"/>
        # <geom name="a" type="hfield" hfield="a" rgba=".5 .5 .7 1"/>

        XML = r"""
        <mujoco model="touchtest">
        <compiler autolimits="true"/>

        <extension>
            <plugin plugin="mujoco.sensor.touch_grid"/>
        </extension>

        <asset>
            <texture name="grid" type="2d" builtin="checker" rgb1=".1 .2 .3" rgb2=".2 .3 .4" width="300" height="300" mark="edge" markrgb=".2 .3 .4"/>
            <material name="grid" texture="grid" texrepeat="3 1" texuniform="true"/>
        </asset>

        <visual>
            <headlight ambient=".7 .7 .7" diffuse=".2 .2 .2" specular="0.1 0.1 0.1"/>
            <map znear="0.01"/>
            <scale contactwidth=".02" contactheight=".5"/>
        </visual>

        <default>
            <geom friction="0.4" solimp="0 0.95 0.02"/>
        </default>

        <statistic center="0 0 1" extent="1" meansize=".1"/>

        <worldbody>
            <light pos="1 0 .3" dir="-1 0 -.3"/>
            <light pos="-1 0 .3" dir="1 0 -.3"/>
            <geom name="floor" pos="0 0 -0.01" type="plane" size="1 1 .01"/>


            <body name="ball" pos="0 0 1">
            <joint name="x" type="slide" axis="1 0 0" damping="1"/>
            <joint name="y" type="slide" axis="0 1 0" damping="1"/>
            <joint name="z" type="slide" axis="0 0 1"/>
            <joint name="rx" axis="1 0 0" springdamper="0.2 1"/>
            <joint name="ry" axis="0 1 0" springdamper="0.2 1"/>
            <geom type="ellipsoid" size=".3 .5 .1" mass="0.1" rgba=".5 .5 .5 .3"/>
            <site name="touch" pos="0 0 .1"/>
            </body>
        </worldbody>

        <sensor>
            <plugin name="touch" plugin="mujoco.sensor.touch_grid" objtype="site" objname="touch">
            <config key="size" value="7 7"/>
            <config key="fov" value="45 45"/>
            <config key="gamma" value="0"/>
            <config key="nchannel" value="3"/>
            </plugin>
        </sensor>
        </mujoco>
        """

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
