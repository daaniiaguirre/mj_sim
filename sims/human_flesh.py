# "The calculation of the theoretical relationship between twist and
# strain (calculations in the Appendix) gave a Young's modulus of 4.2*10^5 N*m^-2
# for the young and 8.5*10^5 N*m^-2 for the older."


# <mujoco>
#   <worldbody>
#     <flexcomp name="FL" type="grid" dim="1" count="3 1 1" mass="3" spacing="0.2 0.2 0.2">
#       <pin id="0"/>
#     </flexcomp>
#   </worldbody>
# </mujoco>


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

        self.threads = [self.spin]

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        b = scene.worldbody.add("body")

        # Create the flexcomp element
        flexcomp = b.add(
            "flexcomp",
            type="grid",
            count="10 9 4",
            spacing=".02 .02 .02",
            pos=".5 .5 .03",
            radius=".0001",
            rgba=".33 .31 0.28 1",
            name="softbody",
            dim="3",
            mass="1",
        )

        # Add the pin element
        flexcomp.add("pin", id="0 32 324 356", range="1 1 1 1 1 1 1 1")

        # Add the contact element
        flexcomp.add(
            "contact",
            condim="6",
            solref="0.01 1",
            solimp=".95 .99 .0001",
            selfcollide="none",
        )

        # Add the edge element
        flexcomp.add("edge", damping="1")

        # Add the plugin element
        plugin = flexcomp.add("plugin", plugin="mujoco.elasticity.solid")
        plugin.add("config", key="poisson", value="0.48")
        plugin.add("config", key="young", value="4.2e5")

        # Create a material that uses the texture
        # human_flesh = scene.worldbody.add(
        #     "flexcomp",
        #     type="box",
        #     name="human_flesh",
        #     dim="3",
        #     pos="0 0 1",
        #     count="3 3 3",
        # )
        # human_flesh.

        # <!-- <flexcomp type="grid" count="24 4 4" spacing=".1 .1 .1" pos=".1 0 1.5"
        #     radius=".0" rgba="0 .7 .7 1" name="softbody" dim="3" mass="7">
        #     <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001" selfcollide="none" />
        #     <edge damping="1" />
        #     <plugin plugin="mujoco.elasticity.shell">
        #         <config key="poisson" value="0.2" />
        #         <config key="young" value="5e4" />
        #     </plugin>
        # </flexcomp> -->
        #         <!--Units are in Pa (SI)-->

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
