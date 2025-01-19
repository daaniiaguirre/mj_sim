from pathlib import Path

import cv2
import glfw
import mujoco as mj
import numpy as np
import spatialmath as sm
from dm_control import mjcf

from robots import Mocap, ShadowHand
from sims import BaseSim
from sims.base_sim import SimSync
from utils.grasping import (
    compute_F,
    compute_G,
    solve_lp2,
)
from utils.mj import ObjType, get_contact_states, get_pose, load_keyframe
from utils.sm import make_tf


def tip_cfg(id: int, thumb: bool = False):
    if not thumb:
        finger_cfg = {
            "0": [-0.009, 0.001, -0.006, -0.513, -0.459, 0.483, 0.540],
            "1": [-0.006, -0.007, -0.008, 0.253, 0.670, -0.653, -0.247],
            "2": [-0.007, -0.006, -0.013, 0.225, 0.703, -0.642, -0.209],
            "3": [-0.009, 0.001, -0.012, -0.531, -0.451, 0.464, 0.546],
            "4": [-0.009, 0.001, 0.000, -0.435, -0.415, 0.553, 0.577],
            "5": [0.006, -0.005, -0.001, 0.146, -0.545, 0.775, -0.284],
            "6": [0.009, 0.001, 0.000, -0.436, 0.414, -0.551, 0.578],
            "7": [0.007, -0.006, -0.007, -0.258, 0.671, -0.649, 0.250],
            "8": [0.000, -0.008, -0.011, -0.001, 0.737, -0.676, 0.002],
            "9": [-0.006, -0.005, -0.001, -0.146, -0.546, 0.775, 0.285],
            "10": [0.009, 0.001, -0.011, -0.528, 0.456, -0.469, 0.542],
            "11": [0.004, -0.000, 0.006, -0.105, 0.214, -0.749, 0.618],
            "12": [0.000, -0.005, 0.003, 0.009, -0.439, 0.898, -0.014],
            "13": [-0.004, -0.000, 0.006, 0.230, -0.062, -0.749, 0.618],
            "14": [0.007, -0.006, -0.014, -0.231, 0.699, -0.642, 0.216],
            "15": [0.009, 0.001, -0.005, -0.506, 0.467, -0.492, 0.533],
            "16": [0.000, -0.008, -0.004, 0.004, -0.638, 0.770, -0.010],
        }
        pose = finger_cfg[str(id)]
    else:
        thumb_cfg = {
            "0": [-0.010, 0.000, -0.004, -0.462, -0.476, 0.537, 0.522],
            "1": [-0.007, -0.007, -0.005, -0.246, -0.642, 0.678, 0.262],
            "2": [-0.007, -0.007, -0.012, 0.223, 0.671, -0.671, -0.223],
            "3": [-0.010, -0.000, -0.011, -0.481, -0.482, 0.519, 0.518],
            "4": [-0.009, 0.001, 0.002, -0.439, -0.425, 0.551, 0.568],
            "5": [0.006, -0.006, 0.001, 0.149, -0.551, 0.772, -0.281],
            "6": [0.009, 0.001, 0.002, -0.441, 0.430, -0.550, 0.564],
            "7": [0.007, -0.007, -0.006, 0.250, -0.640, 0.676, -0.266],
            "8": [0.000, -0.009, -0.009, -0.002, 0.722, -0.691, 0.005],
            "9": [-0.006, -0.006, 0.001, -0.145, -0.549, 0.774, 0.279],
            "10": [0.010, -0.000, -0.010, -0.482, 0.482, -0.518, 0.517],
            "11": [0.004, 0.001, 0.008, -0.180, 0.160, -0.674, 0.698],
            "12": [0.000, -0.005, 0.005, 0.011, -0.443, 0.896, -0.017],
            "13": [-0.005, 0.001, 0.008, 0.184, -0.216, -0.666, 0.690],
            "14": [0.007, -0.007, -0.012, -0.218, 0.675, -0.670, 0.217],
            "15": [0.010, 0.000, -0.005, -0.465, 0.473, -0.533, 0.525],
            "16": [0.000, -0.009, -0.003, 0.003, -0.622, 0.783, -0.007],
        }
        pose = thumb_cfg[str(id)]

    return make_tf(pos=pose[:3], ori=pose[3:])


N_SENSORS = 17


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()
        self._model, self._data = self.init()

        self.sh = ShadowHand(self.model, self.data)

        self.mocap = Mocap(self.model, self.data)

        # self.tasks = []
        # self.tasks = [self.spin]
        self.tasks = [self.stop]

        self.begin = False

        self.N_SENSORS = N_SENSORS

        self.Q = np.zeros(self.sh.info.n_actuators)

        load_keyframe(self.model, self.data, "unnamed_model/s0", self.keyframe_path)

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent

        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        # get global solref
        # scene.option.o_solref = [0.001, 4]

        self.keyframe_path = Path(
            _MJ_SIM / "keyframes" / ("mjx_in_hand_manipulation.xml")
        )

        key_frames = mjcf.from_path(self.keyframe_path)

        scene.attach(key_frames)

        # prop
        cube = scene.worldbody.add("body", name="cube", pos="0.33 0 1.1")
        # cube = scene.worldbody.add("body", name="cube", pos="0.3 0 1.3", mocap="true")
        cube.add(
            "geom",
            name="cube",
            type="box",
            size="0.025 0.025 0.025",
            mass="0.1",
            condim="6",
        )
        cube.add("joint", name="cube", type="free")

        # shadow hand path
        _XML_SHADOW_HAND = Path(_MJ_SIM / "assets/mjx_shadow_hand/right_hand.xml")
        shadow_hand = mjcf.from_path(_XML_SHADOW_HAND)

        scene.worldbody.add(
            "camera",
            name="cam",
            mode="targetbody",
            target="right_shadow_hand/rh_palm",
            pos="0.5 0.5 1.5",
        )

        mocap_body = scene.worldbody.add(
            "body",
            name="mocap",
            pos="0 0 1",
            mocap="true",
        )
        mocap_geom = mocap_body.add(
            "geom", type="box", size="0.01 0.01 0.01", contype="0", conaffinity="0"
        )
        mocap_site = mocap_body.add("site")
        mocap_site.attach(shadow_hand)

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def script(self, ss: SimSync):
        while not self.begin:
            ss.step()
        print("Move to (0,0,1) in meters...")
        self.mocap.move_l(sm.SE3.Ty(0.6) @ self.mocap.T_world_base, ss)

        # once moved, make sure that the target of the mocap is where it currently is
        self.mocap.T_target = self.mocap.T_world_base

    def log(self, ss: SimSync):
        for i in range(100):
            print(f"I logged {i}")
            ss.step()

    def spin(self, ss: SimSync) -> None:
        while True:
            ss.step()

    def stop(self, ss: SimSync) -> None:
        # compute force closure

        tip_names = [finger.info.geom_names[-1] for finger in self.sh.fingers][:-1]

        contact_point_finger = []

        contact_points = []
        contact_normals = []
        contact_frames = []

        ss.step()

        for finger in self.sh.fingers[:-1]:
            _, css = get_contact_states(
                self.data, self.model, "cube", finger.info.geom_names[-1]
            )
            contact_points.append(css[0].pos)
            contact_normals.append(css[0].normal)
            contact_frames.append(css[0].frame.reshape((3, 3)))
            contact_point_finger.append((finger, css[0].pos))

        T_w_cube = get_pose(self.model, self.data, "cube", ObjType.GEOM)

        G = compute_G(
            contact_points=contact_points,
            contact_frames=contact_frames,
            p_world_object=T_w_cube.t,
        )

        test_case = contact_point_finger[0]

        mui = 0.8
        bi = 0.2
        ng = 4
        mu = np.ones(ng) * mui
        b = np.ones(ng) * bi
        F = compute_F(mu, contact_frames)
        # print(compute_Z(self.sh.fingers, contact_points).shape)

        res = solve_lp2(G, F, len(contact_points))

        print(res)

        while True:
            pass

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("You pressed space...")

    def control_loop(self):
        self.mocap.step()

    def tets(self):
        import mediapipe as mp

        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        mp_hands = mp.solutions.hands
        # For webcam input:
        cap = cv2.VideoCapture(0)
        with mp_hands.Hands(
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as hands:
            while cap.isOpened():
                success, image = cap.read()
                if not success:
                    print("Ignoring empty camera frame.")
                    # If loading a video, use 'break' instead of 'continue'.
                    continue

                # To improve performance, optionally mark the image as not writeable to
                # pass by reference.
                image.flags.writeable = False
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = hands.process(image)

                # Draw the hand annotations on the image.
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            image,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style(),
                        )
                # Flip the image horizontally for a selfie-view display.
                cv2.imshow("MediaPipe Hands", cv2.flip(image, 1))
                if cv2.waitKey(5) & 0xFF == 27:
                    break
        cap.release()


if __name__ == "__main__":
    sim = MjSim()
    sim.run()
