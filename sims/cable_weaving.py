from pathlib import Path
from typing import List

import glfw
import mujoco as mj
from dm_control import mjcf
import numpy as np

from robots.mocap import Mocap
from robots.twof85 import Twof85
# from sensors.gelsight_mini.gelsight_mini import GelSightMini
from sims import BaseSim
from sims.base_sim import SimSync, sleep
from utils.math import angle, rotate_vector_2d
from utils.mj import ObjType, get_contact_states, get_names, get_pose, load_keyframe, save_keyframe, set_pose
import spatialmath as sm

from utils.sm import ctraj, make_tf
class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.twof85 = Twof85(self._model, self._data)
        self.mocap = Mocap(self.model, self.data)

        T_w_mocap = get_pose(self.model, self.data,"mocap_site" ,ObjType.SITE)
        T_w_tcp = self.twof85.get_ee_pose()
        self.T_mocap_tcp = T_w_mocap.inv() @ T_w_tcp

        # self.gs_l = GelSightMini(
        #     self.model, self.data, cam_name="robotiq_2f85-gs/left/gelsight_mini"
        # )

        self.spec = {
            "o0": {"name": "task_board/wire_washer_3", "dir": "ccw"},
            "o1": {"name": "task_board/wire_washer_2", "dir": "cw"},
            "o2": {"name": "task_board/wire_washer_1", "dir": "ccw"},
        }

        # self.tasks = [self.spin]
        self.tasks = [self.spin, self.weaving]

        load_keyframe(self.model, self.data, "unnamed_model/s0", self.keyframe_path)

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
        _XML_2F85 = Path(_HERE / "assets/robotiq_2f85/2f85.xml")
        # _XML_2F85 = Path(_HERE / "assets/robotiq_2f85/2f85-gs.xml")
        twof85 = mjcf.from_path(_XML_2F85)

        mocap_body = scene.worldbody.add(
            "body",
            name="mocap",
            pos="0 0 0.1",
            mocap="true",
        )
        mocap_body.add(
            "geom", type="box", size="0.01 0.01 0.01", contype="0", conaffinity="0"
        )
        mocap_site = mocap_body.add("site", name="mocap_site")

        mocap_site.attach(twof85)

        # rgmc practice board
        _XML_BOARD = Path(_HERE / "assets/rgmc_practice_task_board_2020/task_board.xml")
        board = mjcf.from_path(_XML_BOARD)
        scene.attach(board)

        # <site name="usb_clamp" pos="0.36343917 0.2985863  0.0279117" quat="0.50484706  0.50039569 -0.49581474  0.49890014" />

        # attach site to usb_clamp
        usb_clamp_body = board.find("body", "usb_clamp")
        usb_clamp_body.add("site", name="usb_clamp", pos="0.36343917 0.173  0.0279117", euler="0 0 1.57")
        
        # make usb_clamp non colliding
        usb_clamp_geom = board.find("geom", "usb_clamp")
        usb_clamp_geom.contype = 0
        usb_clamp_geom.conaffinity = 0

        # table
        _XML_TABLE = Path(_HERE / "assets/props/flexcell_top.xml")
        table = mjcf.from_path(_XML_TABLE)
        scene.attach(table)

        # cable
        _XML_CABLE = Path(_HERE / "assets/props/cable.xml")
        cable = mjcf.from_path(_XML_CABLE)
        usb_clamp_site = board.find("site", "usb_clamp")

        b = usb_clamp_site.attach(cable)
        # print(b, type(b), b.all_children()[0].name ,"-----")

        # scene.exclude("exclude", body1=b.all_children()[0].name, body2="task_board/usb_clamp")
        # scene.contact.add("exclude", body1="cable/", body2="task_board/usb_clamp")

        # gelsight mini 1 and 2
        # _XML_GS_MINI = Path(_HERE / "assets/gelsight_mini/gelsight_mini.xml")
        # gs_left = mjcf.from_path(_XML_GS_MINI)
        # gs_left.model = "left"
        # gs_l_body = gs_left.find("body", "gelsight_mini")
        # gs_l_body.euler = [1.57, 0, 0.3]
        # gs_right = mjcf.from_path(_XML_GS_MINI)
        # gs_right.model = "right"
        # gs_r_body = gs_right.find("body", "gelsight_mini")
        # gs_r_body.euler = [1.57, 0, 0.3]

        # twof85_left_attach_site = twof85.find("site", "left_attachment_site")
        # twof85_right_attach_site = twof85.find("site", "right_attachment_site")

        # twof85_left_attach_site.attach(gs_left)
        # twof85_right_attach_site.attach(gs_right)

        left_pad = twof85.find("body","left_pad")
        left_pad.axisangle = [1, 0, 0, 0.4]
        right_pad = twof85.find("body","right_pad")
        right_pad.axisangle = [1, 0, 0, 0.4]
        # quit()


        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            ss.step()

    def weaving(self, ss: SimSync):
        T0 = self.init_orientation(self.spec[f"o0"]["name"])
        self.mocap.move_traj(T0, ss)
        T1 = self.move_close(self.spec[f"o0"]["name"])
        self.mocap.move_traj(T1, ss)
        T2 = self.opp()

    @property
    def data(self) -> mj.MjData:
        return self._data

    @property
    def model(self) -> mj.MjModel:
        return self._model

    def keyboard_callback(self, key: int):
        if key is glfw.KEY_SPACE:
            print("You pressed space...")
            save_keyframe(self.model, self.data, "s0", self.keyframe_path)

    def init_orientation(self, geom_name: str, vel: float = 1):
        """
        Rotates the TCP's z-axis to point directly away from a specified object.

        Parameters:
        - geom_name (str): Name of the geometry to avoid.
        - vel (float): Desired rotation velocity in radians per second.

        Returns:
        - np.ndarray: A trajectory of poses from the current TCP pose to the target pose.
        """
        T_w_tcp = self.twof85.get_ee_pose()  # Current TCP pose in world frame
        rx_T_w_tcp = T_w_tcp.R[:2, 0]  # Extract the x-axis of the TCP's rotation matrix

        T_w_o = get_pose(self.model, self.data, geom_name, ObjType.GEOM)

        p_tcp_p_o = T_w_o.t[:2] - T_w_tcp.t[:2]  # Relative 2D position from TCP to object

        # Normalize vectors for angle calculation
        rx_T_w_tcp /= np.linalg.norm(rx_T_w_tcp)
        p_tcp_p_o /= np.linalg.norm(p_tcp_p_o)

        # Compute the angle between the TCP's x-axis and the relative position vector
        phi = angle(rx_T_w_tcp, p_tcp_p_o)  # Angle between current x-axis and target direction
        cross = np.cross(rx_T_w_tcp, p_tcp_p_o)  # Determine rotation direction (2D cross product)

        if cross < 0:
            theta = -phi  # Rotate counter-clockwise
        else:
            theta = np.pi - phi  # Rotate clockwise

        # Compute the target pose by rotating the TCP pose around the z-axis
        T_target = T_w_tcp @ sm.SE3.Rz(theta)

        # Calculate the duration and number of steps for the trajectory
        delta = T_w_tcp.delta(T_target)  # Compute the difference between poses
        duration = np.linalg.norm(delta) / vel  # Compute total rotation time
        trajectory_samples = max(1, int(duration / self.model.opt.timestep))  # Ensure at least one step
        
        c_traj = ctraj(T_w_tcp, T_target, trajectory_samples)

        # transform to control tcp rather than mocap pose
        c_traj = [Ti @ self.T_mocap_tcp.inv() for Ti in c_traj]

        return c_traj

    def move_close(
        self, geom_name: str, radius: float = 0.05, vel: float = 0.3
    ) -> sm.SE3:
        """
        Move towards the object specified by geom_name until within a given radius with constant velocity.

        Parameters:
        - geom_name: str, the name of the geometry to move towards.
        - radius: float, the distance to maintain from the object.
        - vel: float, the velocity of the movement.

        Returns:
        - List[SE3], list of interpolated SE3 transformation matrices representing the trajectory.
        """

        T_w_tcp = self.twof85.get_ee_pose()
        T_w_geom = get_pose(self.model, self.data, geom_name, ObjType.GEOM)
        dpos = T_w_geom.t - T_w_tcp.t
        dt = np.linalg.norm(dpos)

        # Adjust the translation to stop within the specified radius
        if dt > radius:
            pos_unit = dpos / dt
            scale = dt - radius
            pos_unit *= scale
            T1 = make_tf(pos=T_w_tcp.t + pos_unit, ori=T_w_tcp.R)
            # T1 = sm.SE3.Rt(R=T_gripper.R, t=T_gripper.t + pos_unit)
        else:
            T1 = T_w_geom

        # Calculate the duration and number of steps based on the desired velocity
        delta = T_w_tcp.delta(T1)
        duration = np.linalg.norm(delta) / vel
        trajectory_samples = int(duration / self.model.opt.timestep)

        # Generate the interpolated trajectory
        c_traj = ctraj(T_w_tcp, T1, trajectory_samples)

        # c_traj = ctraj(T_, T_target, trajectory_samples)

        # transform to control tcp rather than mocap pose
        c_traj = [Ti @ self.T_mocap_tcp.inv() for Ti in c_traj]

        return c_traj

    def rotate_about(
        self, geom_name: str, dir: str, theta: float, ss: SimSync, n_steps: int = 1000
    ) -> sm.SE3:
        T_washer = get_pose(self.model, self.data, geom_name, ObjType.GEOM)
        T_ee = self.twof85.get_ee_pose()
        trajectory = [T_ee]
        theta = theta if dir == "ccw" else -theta
        for theta in np.linspace(0, theta, n_steps):
            T_ee_washer = T_washer.inv() * T_ee
            Rz = sm.SE3.Rz(theta)
            T_ee_new = T_washer * Rz * T_ee_washer
            trajectory.append(T_ee_new)

        for task_pose in trajectory:
            set_pose(self.model, self.data, self.mocap.name, ObjType.BODY, task_pose @ self.T_mocap_tcp.inv())
            sleep(self.model.opt.timestep, ss, self.model)


    def opp(
        self,
        h: float,
        delta: float,
        theta: float,
        dir: str,
        geom_name: str,
        n_steps: int = 1000,
    ) -> List[sm.SE3]:
        
        def opp1(poses: List[sm.SE3], h: float, obs_name: str, n_steps: int = 1000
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
            T_w_tcp = self.twof85.get_ee_pose()
            T_w_geom = get_pose(self.model, self.data, geom_name, ObjType.GEOM)
            Tz = sm.SE3.Tz(h + (T_w_geom.t[2] - T_w_tcp.t[2]))
            T_world_up = Tz @ T_w_tcp
            # T_world_up = make_tf(
            #     pos=[T_world_tcp.t[0], T_world_tcp.t[1], T_world_obstacle.t[2] + h],
            #     ori=T_world_tcp.R,
            # )
            T = ctraj(T_start=T_w_tcp, T_end=T_world_up, t=n_steps)
            # T = rtb.ctraj(T0=T_world_tcp, T1=T_world_up, t=n_steps)
            poses.extend(T)
            return poses

        def opp2(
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
                # theta = theta
                theta = -theta
            else:
                raise ValueError(f'dir must be either "ccw" or "cw", but "{dir}" was given')

            # get angle between current negative y axis and direction to obstacle
            def get_phi() -> float:
                T_w_ee: sm.SE3 = self.twof85.get_ee_pose()
                tcp_x = T_w_ee.R[:2, 0]
                a = -tcp_x
                T_w_geom = get_pose(self.model, self.data, geom_name, ObjType.GEOM)
                b = T_w_geom.t[:2] - T_w_ee.t[:2]

                return angle(a, b)
                # return min(angle(a, b))

            theta = get_phi() + theta

            T = ctraj(T_start=poses[-1], T_end=poses[-1] @ sm.SE3.Rz(theta), t=n_steps)
            # T = ctraj(T_start=poses[-1], T_end=poses[-1] @ sm.SE3.Rz(theta), t=n_steps)
            # T = rtb.ctraj(T0=poses[-1], T1=poses[-1] @ sm.SE3.Rz(theta), t=n_steps)
            poses.extend(T)

            T_w_geom = get_pose(self.model, self.data, geom_name, ObjType.GEOM)
            T_w_ee: sm.SE3 = self.twof85.get_ee_pose()
            delta_0 = T_w_geom.t[:2] - T_w_ee.t[:2]
            delta_1 = delta * (delta_0 / np.linalg.norm(delta_0))
            # delta_1 = delta * (delta_0 / np.linalg.norm(delta_0))

            delta_pos = np.append(rotate_vector_2d(delta_0 + delta_1, -theta), 0)
            delta_pos = T_w_ee.t + delta_pos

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
                    (delta_0 - T_w_geom.t[:2]), np.sign(theta) * np.pi / 2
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

        def opp3(poses: List[sm.SE3], n_steps: int = 1000) -> List[sm.SE3]:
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

        # poses = []
        # poses = opp1(robot, poses, h, obs_name, n_steps)
        # poses = opp2(robot, poses, delta, theta, dir, obs_name, n_steps)
        # poses = opp3(robot, poses, n_steps)
        # return poses





if __name__ == "__main__":
    sim = MjSim()
    sim.run()
