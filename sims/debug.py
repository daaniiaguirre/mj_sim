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
    get_contact_states,
)


def mjs_cable(
    model_name: str = "cable",
    prefix: str = "cable:",
    curve: str = "0 s 0",
    count: str = "10 1 1",
    twist: float = 60000.0,
    bend: float = 10000000.0,
    vmax: float = 0,
    size: str = "0.915 .1 4",
    mass: float = 0.00035,
) -> mj.MjSpec:
    _XML = f"""
<mujoco model="{model_name}">
    <extension>
        <plugin plugin="mujoco.elasticity.cable"/>
    </extension>

    <worldbody>
    
        <body name="{model_name}">
            <composite prefix="{prefix}" type="cable" curve="{curve}" count="{count}" size="{size}" initial="none">
                <plugin plugin="mujoco.elasticity.cable">
                    <config key="twist" value="{twist}" />
                    <config key="bend" value="{bend}" />
                    <config key="vmax" value="{vmax}" />
                </plugin>
                <joint kind="main" damping="1e-2" armature="0.001" />
                <geom type="capsule"
						size=".002"
						rgba="0.2 0.2 0.2 1"
						mass="{mass}"
						friction="0.3 0.3 0.3"
						condim="4"
						solref="0.00001 1 "
                />
            </composite>
        </body>
    </worldbody>

</mujoco>
    """

    return mj.MjSpec.from_string(_XML)


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin]

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")

        scene = mj.MjSpec.from_file(str(_XML_SCENE))

        cable = mjs_cable(curve="0 s 0", count="50 1 1")

        scene.worldbody.add_frame(
            name="cable",
            pos=[0, 0, 0],
            euler=np.array([0, 0, 0]),
        ).attach_body(cable.worldbody.first_body(), "cable/").add_freejoint()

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
    sim.run()
