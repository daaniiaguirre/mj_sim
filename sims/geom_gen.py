import time
from pathlib import Path

import glfw
import mujoco
import mujoco as mj
import mujoco.viewer
import numpy as np
import spatialmath as sm
from dm_control import mjcf

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils import draw
from utils.mj import (
    ObjType,
    RobotInfo,
    get_contact_states,
    get_pose,
)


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

        prop = scene.worldbody.add("body", name="prop", pos="0 0 0.13")
        prop.add("freejoint")
        prop.add("geom", name="prop", type="sphere", size="0.1")

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def add_visual_capsule(
        self,
        scene: mj.MjvScene,
        point1: np.ndarray,
        point2: np.ndarray,
        radius: float,
        rgba: tuple,
    ):
        """Adds one capsule to an mjvScene."""
        if scene.ngeom >= scene.maxgeom:
            return
        scene.ngeom += 1  # increment ngeom
        # initialise a new capsule, add it to the scene using mjv_connector
        mujoco.mjv_initGeom(
            geom=scene.geoms[scene.ngeom - 1],
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.zeros(9),
            rgba=rgba.astype(np.float32),
        )
        mujoco.mjv_connector(
            scene.geoms[scene.ngeom - 1],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            radius,
            point1,
            point2,
        )

    # def frame(
    #     self, scene: mj.MjvScene, T: sm.SE3, scale: float = 0.1, name: str = "test"
    # ) -> None:
    #     # def add_arrow(scene, from_, to, radius=0.03, rgba=[0.2, 0.2, 0.6, 1]):
    #     """Add an arrow to the scene."""
    #     red = np.array([1, 0, 0, 1])
    #     green = np.array([0, 1, 0, 1])
    #     blue = np.array([0, 0, 1, 1])

    #     for i, color in enumerate([red, green, blue]):
    #         scene.geoms[scene.ngeom].category = mj.mjtCatBit.mjCAT_STATIC
    #         mj.mjv_initGeom(
    #             geom=scene.geoms[scene.ngeom],
    #             type=mj.mjtGeom.mjGEOM_ARROW,
    #             size=np.zeros(3),
    #             pos=np.zeros(3),
    #             mat=np.zeros(9),
    #             rgba=np.asarray(color).astype(np.float32),
    #         )
    #         mj.mjv_connector(
    #             geom=scene.geoms[scene.ngeom],
    #             type=mj.mjtGeom.mjGEOM_ARROW,
    #             width=scale / 20,
    #             from_=T.t,
    #             to=T.t + T.R[:, i] * scale,
    #         )
    #         scene.ngeom += 1

    #     geom = scene.geoms[scene.ngeom]
    #     mujoco.mjv_initGeom(
    #         geom,
    #         type=mujoco.mjtGeom.mjGEOM_LABEL,
    #         size=np.array([0.2, 0.2, 0.2]),  # label_size
    #         pos=T.t
    #         + np.array(
    #             [0.01, 0.01, 0.01]
    #         ),  # lebel position, here is 1 meter above the root joint
    #         mat=T.R.flatten(),  # label orientation, here is no rotation
    #         rgba=np.array([0.1, 0.1, 0.1, 1]),  # invisible
    #     )
    #     geom.label = name  # receive string input only
    #     scene.ngeom += 1

    def spin(self, ss: SimSync):
        while True:
            ss.step()

    def key_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            T_w_ball = get_pose(self.model, self.data, "prop", obj_type=ObjType.BODY)
            draw.frame(
                self.scene,
                T=T_w_ball,
                # point1=T_w_ball.t,
                # point2=T_w_ball.t + np.array([0, 0, 0.01]),
                # radius=0.01,
                # rgba=np.array([0.5, 0, 0, 1]),
            )
            # self.add_visual_capsule(
            #     self.scene,
            #     point1=T_w_ball.t,
            #     point2=T_w_ball.t + np.array([0, 0, 0.01]),
            #     radius=0.01,
            #     rgba=np.array([0.5, 0, 0, 1]),
            # )

    def run(self, show_left_ui: bool = True, show_right_ui: bool = True):
        with mujoco.viewer.launch_passive(
            model=self.model,
            data=self.data,
            key_callback=self.key_callback,
            show_left_ui=show_left_ui,
            show_right_ui=show_right_ui,
        ) as viewer:
            self.scene = viewer.user_scn
            while viewer.is_running():
                step_start = time.time()

                mj.mj_step(self.model, self.data)

                viewer.sync()
                # Rudimentary time keeping, will drift relative to wall clock.
                time_until_next_step = self.model.opt.timestep - (
                    time.time() - step_start
                )
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)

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
