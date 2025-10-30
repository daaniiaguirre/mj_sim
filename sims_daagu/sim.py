import mujoco as mj
from pathlib import Path
import numpy as np
from sims import BaseSim
from sims.base_sim import SimSync
import glfw
from robot_descriptions import ur5e_mj_description
from robot_descriptions import robotiq_2f85_mj_description
from robots.ur_robot import URRobot
from utils.mj import get_pose, ObjType
from utils.sm import ctraj, jtraj
from sensors.camera import Camera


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
    
        <body name="{model_name}" pos="0.3 -0.4 0">
            <composite prefix="{prefix}" type="cable" curve="{curve}" count="{count}" size="{size}" initial="none">
                <plugin plugin="mujoco.elasticity.cable">
                    <config key="twist" value="{twist}" />
                    <config key="bend" value="{bend}" />
                    <config key="vmax" value="{vmax}" />
                </plugin>
                <joint kind="main" damping="1e-2" armature="0.001" />
                <geom type="capsule"
						size=".005"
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

        self.threads = [self.spin, self.ctrl]

        self.arm_actuator_ids = [self._model.actuator("ur5e/shoulder_lift").id,
                            self._model.actuator("ur5e/shoulder_pan").id,
                            self._model.actuator("ur5e/elbow").id,
                            self._model.actuator("ur5e/wrist_1").id,
                            self._model.actuator("ur5e/wrist_2").id,
                            self._model.actuator("ur5e/wrist_3").id]

        self.T_w_tcp = get_pose(self.model, self.data, "ur5e/gripper/pinch", ObjType.SITE)
        print("Initial TCP pose:\n", self.T_w_tcp)

        self.cam = Camera(self._model, self._data, "rs_rgb")

    def init(self) -> tuple[mj.MjModel, mj.MjData]:
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "sims_daagu/scene.xml")

        scene = mj.MjSpec.from_file(str(_XML_SCENE))

        cable = mjs_cable(curve="0 s 0", count="50 1 1", size="0.5 .01 4")

        robot = mj.MjSpec.from_file(ur5e_mj_description.MJCF_PATH)

        self._q = [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0]

        gripper = mj.MjSpec.from_file(robotiq_2f85_mj_description.MJCF_PATH)


        robot.site("attachment_site").attach_body(gripper.worldbody.first_body(), prefix="gripper/")


        scene.worldbody.add_frame(name="robot").attach_body(robot.worldbody.first_body(),prefix="ur5e/")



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

    def ctrl(self, ss: SimSync):
        for i, q in enumerate(self._q):
            self._data.actuator(self.arm_actuator_ids[i]).ctrl = q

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
            # self.cam.capture()
            self.cam.save("daagu_view.png")
            print("You pressed space...")


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
