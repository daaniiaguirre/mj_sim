from pathlib import Path

import glfw
import mujoco as mj
from dm_control import mjcf
import numpy as np

from robots.mocap import Mocap
from robots.twof85 import Twof85
# from sensors.gelsight_mini.gelsight_mini import GelSightMini
from sims import BaseSim
from sims.base_sim import SimSync, sleep
from utils.math import angle
from utils.mj import ObjType, get_contact_states, get_names, get_pose, load_keyframe, save_keyframe, set_pose
import spatialmath as sm

from utils.sm import ctraj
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

        # print(get_contact_states(self.data, self.model))
        # print(get_names(self.model, ObjType.BODY))
        # quit()
    def init(self):
        # root
        _HERE = Path(__file__).parent.parent

        a = 0
        # init keyframe path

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
        self.direct_towards(self.spec[f"o0"]["name"], ss)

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

    def direct_towards(self, geom_name: str, ss: SimSync, vel: float = 1):
        """
        Rotates the TCP's x-axis to point directly away from a specified object.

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

        for task_pose in c_traj:
            set_pose(self.model, self.data, self.mocap.name, ObjType.BODY, task_pose @ self.T_mocap_tcp.inv())
            sleep(self.model.opt.timestep, ss, self.model)



if __name__ == "__main__":
    sim = MjSim()
    sim.run()
