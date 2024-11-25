from pathlib import Path
from typing import List

import glfw
import mujoco as mj
import numpy as np
import spatialmath as sm
from dm_control import mjcf

from robots import BaseRobot
from robots.mocap import Mocap
from robots.twof85 import Twof85
from sims import BaseSim
from sims.base_sim import SimSync, sleep
from utils.math import angle, rotate_vector_2d
from utils.mj import ObjType, get_pose, load_keyframe
from utils.sm import ctraj, make_tf


def opp(
    robot: BaseRobot,
    h: float = 0.04,
    delta: float = np.deg2rad(25),
    theta: float = 0.05,
    dir="cw",
    obs_name="task_board/wire_washer_3",
    n_steps: int = 1000,
) -> List[sm.SE3]:
    poses = []
    poses = opp1(robot, poses, h, obs_name, n_steps)
    poses = opp2(robot, poses, delta, theta, dir, obs_name, n_steps)
    poses = opp3(robot, poses, n_steps)
    return poses


def opp1(
    robot: BaseRobot, poses: List[sm.SE3], h: float, obs_name: str, n_steps: int = 1000
) -> List[sm.SE3]:
    """
    Generate a Cartesian trajectory from the end effector pose to a new pose above an obstacle.

    Parameters
    ----------
    poses : List[sm.SE3]
        List of poses (SE3 transformations).
    h : float
        Height above the obstacle.
    obs_name : str
        Name of the obstacle geometry.
    n_steps : int, optional
        Number of steps in the generated trajectory, by default 1000.

    Returns
    -------
    List[sm.SE3]
        Updated list of poses with the generated trajectory appended.
    """
    T_world_obstacle = get_pose(robot.model, robot.data, obs_name, ObjType.GEOM)
    T_world_tcp = get_pose(robot.model, robot.data, "robotiq_2f85-gs/tcp", ObjType.SITE)
    Tz = sm.SE3.Tz(h + (T_world_obstacle.t[2] - T_world_tcp.t[2]))
    T_world_up = Tz @ T_world_tcp
    # T_world_up = make_tf(
    #     pos=[T_world_tcp.t[0], T_world_tcp.t[1], T_world_obstacle.t[2] + h],
    #     ori=T_world_tcp.R,
    # )
    T = ctraj(T_start=T_world_tcp, T_end=T_world_up, t=n_steps)
    # T = rtb.ctraj(T0=T_world_tcp, T1=T_world_up, t=n_steps)
    poses.extend(T)
    return poses


def opp2(
    robot: BaseRobot,
    poses: List[sm.SE3],
    delta: float,
    theta: float,
    dir: str,
    obs_name: str,
    n_steps: int = 1000,
) -> List[sm.SE3]:
    """
    Generate a Cartesian trajectory around an obstacle.

    Parameters
    ----------
    poses : List[sm.SE3]
        List of poses (SE3 transformations).
    delta : float
        Distance over the obstacle.
    theta : float
        Angle of rotation around the obstacle (in radians).
    dir : str
        Direction of rotation ("ccw" for counterclockwise, "cw" for clockwise).
    obs_name : str
        Name of the obstacle geometry.
    n_steps : int, optional
        Number of steps in the generated trajectory, by default 1000.

    Returns
    -------
    List[sm.SE3]
        Updated list of poses with the generated trajectory appended.
    """
    if dir == "ccw":
        theta = theta
    elif dir == "cw":
        theta = -theta
    else:
        raise ValueError(f'dir must be either "ccw" or "cw", but "{dir}" was given')

    # get angle between current negative y axis and direction to obstacle
    def get_phi() -> float:
        T_w_ee: sm.SE3 = get_pose(
            robot.model, robot.data, "robotiq_2f85-gs/tcp", ObjType.SITE
        )
        tcp_x = T_w_ee.R[:2, 0]
        a = -tcp_x
        T_w_o = get_pose(robot.model, robot.data, obs_name, ObjType.GEOM)
        b = T_w_o.t[:2] - T_w_ee.t[:2]

        return min(angle(a, b))

    theta = get_phi() + theta

    T = ctraj(T_start=poses[-1], T_end=poses[-1] @ sm.SE3.Rz(theta), t=n_steps)
    # T = ctraj(T_start=poses[-1], T_end=poses[-1] @ sm.SE3.Rz(theta), t=n_steps)
    # T = rtb.ctraj(T0=poses[-1], T1=poses[-1] @ sm.SE3.Rz(theta), t=n_steps)
    poses.extend(T)

    T_world_obstacle = get_pose(robot.model, robot.data, obs_name, ObjType.GEOM)
    T_world_tcp = get_pose(robot.model, robot.data, "robotiq_2f85-gs/tcp", ObjType.SITE)
    delta_0 = T_world_obstacle.t[:2] - T_world_tcp.t[:2]
    delta_1 = delta * (delta_0 / np.linalg.norm(delta_0))
    # delta_1 = delta * (delta_0 / np.linalg.norm(delta_0))

    delta_pos = np.append(rotate_vector_2d(delta_0 + delta_1, -theta), 0)
    delta_pos = T_world_tcp.t + delta_pos

    # make height the h value for opp
    delta_pos[2] = poses[-1].t[2]
    # T_world_over = make_tf(pos=delta_pos, ori=poses[-1].R)

    def get_ortho_pose() -> np.ndarray:
        """
        Create an SE3 pose with the x-axis orthogonal to delta_0 in the xy-plane.

        Returns
        -------
        sm.SE3
            The SE3 transformation with the new orientation.
        """
        # Calculate the new x-axis orthogonal to delta_0
        new_neg_x = rotate_vector_2d(
            (delta_0 - T_world_obstacle.t[:2]), np.sign(theta) * np.pi / 2
        )
        new_x = np.append(new_neg_x, 0)

        # z-axis (unit vector pointing up)
        z = np.array([0, 0, -1])

        # Compute the new y-axis as the cross product of the new x-axis and the z-axis
        y = np.cross(new_x, z)

        # Stack new_x, y, and z into a rotation matrix
        R = np.column_stack((new_x, y, z))

        # Create the SE3 pose
        return R

    R = get_ortho_pose()

    T_world_over = make_tf(pos=delta_pos, ori=R) @ sm.SE3.Rz(np.sign(theta) * np.pi)
    T = ctraj(T_start=poses[-1], T_end=T_world_over, t=n_steps)
    # T = rtb.ctraj(T0=poses[-1], T1=T_world_over, t=n_steps)
    poses.extend(T)
    return poses


def opp3(robot: BaseRobot, poses: List[sm.SE3], n_steps: int = 1000) -> List[sm.SE3]:
    """
    Generate a Cartesian trajectory from the last pose in poses to a new pose with the same
    xy position but the z position of the current end effector pose.

    Parameters
    ----------
    poses : List[sm.SE3]
        List of poses (SE3 transformations).
    n_steps : int, optional
        Number of steps in the generated trajectory, by default 1000.

    Returns
    -------
    List[sm.SE3]
        Updated list of poses with the generated trajectory appended.
    """
    end_pos = poses[-1].t.copy()  # Make a copy of the translation vector
    end_pos[2] = poses[0].t[2]
    # end_pos[2] = T_world_tcp.t[2]

    T = ctraj(
        T_start=poses[-1],
        T_end=make_tf(pos=end_pos, ori=poses[-1].R),
        t=n_steps,
    )
    # T = rtb.ctraj(T0=poses[-1], T1=make_tf(pos=end_pos, ori=T_world_tcp.R), t=n_steps)
    poses.extend(T)
    return poses


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.twof85 = Twof85(self._model, self._data)

        # self.gs_l = GelSightMini(
        #     self.model, self.data, cam_name="robotiq_2f85-gs/left/gelsight_mini"
        # )

        self.mocap = Mocap(self.model, self.data)

        self.tasks = [self.spin, self.step]

        load_keyframe(self.model, self.data, "unnamed_model/s0", self.keyframe_path)

        self.twof85.set_ctrl([255])

        h = 0.04
        theta = np.deg2rad(25)
        delta = 0.05

        self.OPP = opp(
            self.twof85, h=h, theta=theta, delta=delta, dir="ccw", n_steps=200
        )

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

        l = twof85.find("body", "left_pad")
        r = twof85.find("body", "right_pad")

        l.euler = [np.deg2rad(30 / 2), 0, 0]
        r.euler = [np.deg2rad(30 / 2), 0, 0]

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

        # twof85_left_attach_site.attach(gs_left)
        # twof85_right_attach_site.attach(gs_right)

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            ss.step()

    def step(self, ss: SimSync):
        T_W_MOCAP = get_pose(self.model, self.data, "mocap", ObjType.BODY)
        T_W_TCP = get_pose(self.model, self.data, "robotiq_2f85-gs/tcp", ObjType.SITE)
        T_MOCAP_TCP = T_W_MOCAP.inv() @ T_W_TCP

        for i in range(20):
            sleep(self.model.opt.timestep, ss, self.model)

        for oppi in self.OPP:
            self.mocap.T_target = oppi @ T_MOCAP_TCP.inv()
            self.mocap.step()
            sleep(self.model.opt.timestep, ss, self.model)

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
