import pickle
from datetime import datetime
from pathlib import Path

import cv2
import glfw
import mujoco as mj
import numpy as np
from dm_control import mjcf

from robots import ShadowHand
from sensors.camera.camera import Camera
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import ObjType, get_contact_states, get_pose

GOAL = [
    (0.39105314016342163, 0.8671271800994873, 6.057428549866017e-07),
    (0.4733448922634125, 0.8177995085716248, -0.038040995597839355),
    (0.5343392491340637, 0.7267213463783264, -0.053862396627664566),
    (0.5762052536010742, 0.6484337449073792, -0.06716576218605042),
    (0.6224284172058105, 0.6007897853851318, -0.08027268946170807),
    (0.4698273241519928, 0.5860810875892639, -0.030129097402095795),
    (0.4931521415710449, 0.4799830913543701, -0.053580138832330704),
    (0.5040444135665894, 0.4100379943847656, -0.07362304627895355),
    (0.5099260807037354, 0.34794360399246216, -0.08937621116638184),
    (0.41585642099380493, 0.5726377964019775, -0.03072975017130375),
    (0.4223714768886566, 0.4528743624687195, -0.051333632320165634),
    (0.4239409863948822, 0.3763905167579651, -0.06973762065172195),
    (0.4224693179130554, 0.3097369372844696, -0.08367805927991867),
    (0.36501678824424744, 0.5887031555175781, -0.036446087062358856),
    (0.3503651022911072, 0.4796421527862549, -0.05939394608139992),
    (0.3428906798362732, 0.40774211287498474, -0.0774666965007782),
    (0.338241308927536, 0.34255412220954895, -0.09009022265672684),
    (0.3163241147994995, 0.6298489570617676, -0.04597633704543114),
    (0.27792829275131226, 0.555717408657074, -0.06997169554233551),
    (0.25432121753692627, 0.5036528706550598, -0.08288857340812683),
    (0.23635585606098175, 0.45015352964401245, -0.09098203480243683),
]


def compute_joint_angles(joint_values):
    """
    Compute the joint angles for each finger based on the landmark positions.

    Args:
        joint_values (list of tuples): List of (x, y, z) coordinates of the 21 landmarks.

    Returns:
        dict: Dictionary containing joint angles for each finger.
    """

    def vector(p1, p2):
        """Compute the vector from p1 to p2."""
        return np.array(p2) - np.array(p1)

    def angle_between(v1, v2):
        """Compute the angle (in radians) between two vectors using the dot product."""
        v1 = v1 / np.linalg.norm(v1)
        v2 = v2 / np.linalg.norm(v2)
        return np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))

    # MediaPipe landmark indices
    fingers = {
        "thumb": [1, 2, 3, 4],
        "index": [5, 6, 7, 8],
        "middle": [9, 10, 11, 12],
        "ring": [13, 14, 15, 16],
        "pinky": [17, 18, 19, 20],
    }

    joint_angles = {}

    for finger, indices in fingers.items():
        angles = []
        for i in range(len(indices) - 2):
            v1 = vector(joint_values[indices[i]], joint_values[indices[i + 1]])
            v2 = vector(joint_values[indices[i + 1]], joint_values[indices[i + 2]])
            angles.append(np.degrees(angle_between(v1, v2)))  # Convert to degrees
        joint_angles[finger] = angles

    return joint_angles


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()
        self._model, self._data = self.init()

        self.sh = ShadowHand(self.model, self.data)
        self.cam = Camera(self.model, self.data)
        self.qpos = [
            0.0,
            7.033413485332669e-32,
            -0.05935246559089657,
            3.9031278209444625e-18,
            0.9212116472537081,
            -0.0005650339461185403,
            -0.00020562351403852056,
            3.252606517453087e-18,
            1.0710724062031518,
            -0.0005025990601616257,
            -0.00017011978592599154,
            -3.144186300204618e-18,
            1.0710724064624562,
            -0.0005025562453646165,
            -0.0001701188490553948,
            -0.0021637285597618347,
            -2.2738201352286554e-05,
            1.0710435372299434,
            -0.000504929234928258,
            -0.0001704925747774549,
            0.19835828598870608,
            1.1088343047197364,
            0.062135134734085704,
            0.07902132969085764,
            0.0007461537922578655,
        ]
        self.qvel = [
            0.0,
            -3.853685040888669e-30,
            -3.267971578875361e-15,
            7.842059756485943e-29,
            -5.247619503782905e-14,
            1.2225698843694835e-17,
            1.257555064027828e-17,
            7.899558737452703e-29,
            -4.774880927239625e-14,
            5.088277113421308e-17,
            1.2853322660997033e-17,
            -7.712283278363139e-29,
            5.965729817439593e-14,
            4.011296546425817e-17,
            9.79917958298559e-18,
            2.0275722011166863e-16,
            -1.6433950290122314e-18,
            1.0712216562707226e-13,
            4.393135372880134e-17,
            -3.8066454970704876e-18,
            1.2195928449550151e-14,
            1.0989595426593074e-13,
            2.9076428000639785e-15,
            6.3802744279090995e-15,
            -5.266543598518175e-17,
        ]
        self.ctrl = [
            0.0,
            0.0,
            0.17798999999999987,
            1.1242400000000001,
            0.07119600000000001,
            0.07679100000000005,
            0.0,
            0.0,
            0.938684,
            0.0,
            0.0,
            0.0,
            1.085308,
            0.0,
            0.0,
            0.0,
            1.085308,
            0.0,
            0.0,
            0.0,
            0.0,
            1.085308,
            0.0,
            0.0,
        ]
        self.ctrl = [
            -0.10474,
            -0.6981,
            0.17799,
            1.12424,
            0.09423,
            0.076791,
            0.0,
            -0.3491,
            1.268588,
            0.0,
            0.0,
            0.041892,
            1.076144,
            0.0,
            0.0,
            -0.230406,
            1.47936,
            0.0,
            0.0,
            0.11781,
            -0.3491,
            1.571,
            0.0,
            0.0,
        ]
        self.ctrl2 = [
            -0.10474,
            -0.6981,
            -0.59679,
            0.65377,
            -0.033504,
            0.278876,
            0.0,
            -0.3491,
            1.231932,
            0.617944,
            0.590452,
            -0.13964,
            0.874536,
            0.6546,
            1.011996,
            -0.10473,
            0.83788,
            0.755404,
            0.856208,
            0.223839,
            -0.3491,
            0.828716,
            1.20444,
            0.095596,
        ]
        self.q0 = [
            -1.04963289e-01,
            -6.98837833e-01,
            -3.49071825e-01,
            1.23209432e00,
            6.18007680e-01,
            5.90468252e-01,
            -1.39640258e-01,
            8.74626870e-01,
            6.54655190e-01,
            1.01201206e00,
            -1.04751869e-01,
            8.37961504e-01,
            7.55460316e-01,
            8.56224173e-01,
            2.23719582e-01,
            -3.49092714e-01,
            8.28824359e-01,
            1.20450611e00,
            9.56119961e-02,
            -5.96931947e-01,
            6.53821400e-01,
            -3.34895374e-02,
            2.78817621e-01,
            -1.29995739e-05,
        ]

        self.tasks = [self.spin]
        self.data.qpos = self.q0

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent

        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # get global solref
        scene.option.o_solref = [0.00000001, 4]

        # prop
        # _XML_PROP = Path(_MJ_SIM / "assets/wrs2018/15_SBARB6200ZZ_30.xml")
        # prop = mjcf.from_path(_XML_PROP)

        # prop_base = prop.worldbody.find("body", "15_SBARB6200ZZ_30")
        # prop_base.pos = [0.1, 0.2, 0.1]

        # prop_attachment_frame = scene.attach(prop)
        # prop_attachment_frame.add("freejoint", name="prop_freejoint")
        # print(prop_attachment_frame)
        # prop_attachment_frame.add("freejoint", name="free")
        # prop_attachment_frame.mocap = "true"

        # prop = scene.worldbody.add("body", name="prop", pos="0.1 0 0.1", mocap="true")
        # prop.add("geom", name="prop", type="box", size="0.025 0.025 0.025")

        prop_body = scene.worldbody.add(
            "body", name="prop", mocap="true", pos="0.02165 -0.008 0.4272"
        )
        prop_body.add("geom", type="cylinder", size=f"{0.054 / 2} {0.008 / 2}")
        prop_body.add(
            "geom",
            type="cylinder",
            size=f"{0.036 / 2} {(0.022 / 2)}",
            pos=f"0 0 {0.008 / 2 + 0.022 / 2}",
        )

        # shadow hand path
        _XML_SHADOW_HAND = Path(_MJ_SIM / "assets/shadow_hand/shadow_rh.xml")
        shadow_hand = mjcf.from_path(_XML_SHADOW_HAND)

        shadow_hand_base = shadow_hand.find("body", "rh_forearm_base")

        del shadow_hand_base.quat
        shadow_hand_base.axisangle = [0, 1, 0, 0]
        # shadow_hand_base.axisangle = [0, 1, 0, -1.57]
        shadow_hand_base.pos = [0, 0, 0.1]

        # add sites to finger tips
        for body in shadow_hand.find_all("body"):
            if "distal" in body.name:
                THUMB = True if "th" in body.name else False

                body.add("site", name=f"{body.name}_tip", pos="0 0 0.026")

        sha = scene.attach(shadow_hand)

        # sha.add("freejoint")

        # camera
        scene.worldbody.add(
            "camera",
            name="cam",
            pos="-0.4 -0.4 0.4",
            mode="targetbody",
            target=f"{shadow_hand.model}/rh_palm",
        )

        # print(scene.to_xml_string())

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        print(m.nmocap)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        self.sh.set_ctrl(self.ctrl2)

        while True:
            # print(get_bodies_in_contact(self.data, self.model))
            # print(get_pose(self.model, self.data, "prop", ObjType.BODY))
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
            img = self.cam.image
            tip_names = [
                self.sh.th.info.geom_names[-1],
                self.sh.ff.info.geom_names[-1],
                self.sh.mf.info.geom_names[-1],
                self.sh.rf.info.geom_names[-1],
                self.sh.lf.info.geom_names[-1],
            ]
            in_contact, css = get_contact_states(
                self.data,
                self.model,
                tip_names,
                # self.data, self.model, tip_names, "prop"
            )
            T_w_palm = get_pose(
                self.model, self.data, f"{self.sh.name}/rh_palm", ObjType.BODY
            )
            T_w_base = get_pose(
                self.model, self.data, f"{self.sh.name}/rh_forearm_base", ObjType.BODY
            )
            T_w_tips = [
                (
                    tip_name,
                    get_pose(
                        self.model,
                        self.data,
                        tip_name,
                        ObjType.SITE,
                    ),
                )
                for tip_name in self.sh.info.site_names[1:]
            ]
            print(css)

            negative_points = np.array(
                [
                    get_pose(self.model, self.data, jn, ObjType.JOINT).t
                    for jn in self.sh.info.joint_names
                ]
            )

            if in_contact and len(css) > 1:
                # if True:
                # create data dir
                save_folder = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = Path("data/in_hand_pose_estimation/" + save_folder)
                path.mkdir(parents=True, exist_ok=True)

                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                cv2.imwrite(path / "img.png", img)
                with open(path / "css.pickle", "wb") as f:
                    pickle.dump(css, f)
                with open(path / "T_w_palm.pickle", "wb") as f:
                    pickle.dump(T_w_palm, f)
                with open(path / "T_w_base.pickle", "wb") as f:
                    pickle.dump(T_w_base, f)
                with open(path / "T_w_tips.pickle", "wb") as f:
                    pickle.dump(T_w_tips, f)
                with open(path / "negative_points.pickle", "wb") as f:
                    pickle.dump(negative_points, f)

                print("saved data state!")
            else:
                print("no contact")
        if key is glfw.KEY_PERIOD:
            negative_points = np.array(
                [
                    get_pose(self.model, self.data, jn, ObjType.JOINT).t
                    for jn in self.sh.info.joint_names
                ]
            )
            # print(negative_points)
            print(self.sh.q)


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
