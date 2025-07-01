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

        # Add the texture to the asset section
        scene.asset.add(
            "texture",
            name="cloth_texture",
            file=(
                _HERE / "assets/props/assets/yoda-git-gud.png"
            ).as_posix(),  # Update this path to your actual texture file
            type="2d",
        )

        # Create a material that uses the texture
        scene.asset.add(
            "material",
            name="cloth_material",
            texture="cloth_texture",
            specular="1",
            shininess="1",
        )
        cloth = scene.worldbody.add(
            "composite",
            type="grid",
            count="9 9 1",
            spacing="0.05",
            offset="0 0 1",
        )

        cloth_geom = cloth.all_children()[0]
        cloth_geom.size = "0.02"

        cloth.add("pin", coord="0 0")
        cloth.add("pin", coord="8 0")

        cloth_skin = cloth.all_children()[2]
        cloth_skin.material = "cloth_material"
        cloth_skin.inflate = "0.001"
        cloth_skin.subgrid = "3"
        cloth_skin.texcoord = "true"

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
