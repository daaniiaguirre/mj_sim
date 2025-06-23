import time
from pathlib import Path

import glfw

# inspiration: https://arxiv.org/pdf/1709.10087
import mink
import mujoco as mj
import mujoco.viewer
import numpy as np
import pandas as pd
import spatialmath as sm
from dm_control import mjcf
from loop_rate_limiters import RateLimiter

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    ObjType,
    RobotInfo,
    get_bodies_in_contact,
    get_contact_states,
    get_geom_distance,
    get_pose,
    jnt2act,
    set_pose,
)
from utils.sm import make_tf


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()
        self.fingers = ["thumb", "first", "middle", "ring", "little"]
        self.fingers_abb = ["th", "ff", "mf", "rf", "lf"]
        self.robot_name = "RH56DFTP_2R"
        # self.robot_name = "shadow_rh"
        # self.robot_name = "left_shadow_hand"

        self.tip_names = [
            f"{self.robot_name}/th_tip",
            f"{self.robot_name}/ff_tip",
            f"{self.robot_name}/mf_tip",
            f"{self.robot_name}/rf_tip",
            f"{self.robot_name}/lf_tip",
        ]

        self.dataset = pd.read_csv("data/demo/pick_up/2025_05_16_15_34_12.csv")
        self.prop_pose = self.get_prop_traj()
        self.fingers_traj = {
            f"{self.fingers[i]}_target": self.get_finger_traj(fn)
            for i, fn in enumerate(self.fingers_abb)
        }
        # self.fingers_traj = {fn: self.get_finger_traj(fn) for fn in self.fingers}

        dp = self.prop_pose[0].t.copy() - np.array([0, 0, 0.04])  # to normalize dataset

        for T in self.prop_pose:
            T.t -= dp

        for fn, T in self.fingers_traj.items():
            for Ti in T:
                Ti.t -= dp

        self._model, self._data = self.init()

        self.robot_info = RobotInfo(self.model, self.robot_name)
        self.ik_conf = mink.Configuration(self.model)
        self.posture_task = mink.PostureTask(self.model, cost=1e-2)

        self.finger_tasks = []

        for finger in self.fingers:
            task = mink.FrameTask(
                frame_name=f"{self.robot_name}/{finger}",
                frame_type="site",
                position_cost=1.0,
                orientation_cost=0.0,
                lm_damping=1.0,
            )
            self.finger_tasks.append(task)

        self.i = 0

        self.threads = [self.spin2]

    def get_prop_traj(self) -> list[sm.SE3]:
        x = self.dataset["prop_x"].to_numpy()
        y = self.dataset["prop_y"].to_numpy()
        z = self.dataset["prop_z"].to_numpy()
        qw = self.dataset["prop_qx"].to_numpy()
        qx = self.dataset["prop_qw"].to_numpy()
        qy = self.dataset["prop_qy"].to_numpy()
        qz = self.dataset["prop_qz"].to_numpy()
        T = []
        for xi, yi, zi, qwi, qxi, qyi, qzi in zip(x, y, z, qw, qx, qy, qz):
            T.append(make_tf(pos=[xi, yi, zi], ori=[qwi, qxi, qyi, qzi]))
        return T

    def get_finger_traj(self, finger: str) -> list[sm.SE3]:
        X = self.dataset[f"rh_{finger}_x"].to_numpy()
        Y = self.dataset[f"rh_{finger}_y"].to_numpy()
        Z = self.dataset[f"rh_{finger}_z"].to_numpy()

        QW = self.dataset[f"rh_{finger}_qw"].to_numpy()
        QX = self.dataset[f"rh_{finger}_qx"].to_numpy()
        QY = self.dataset[f"rh_{finger}_qy"].to_numpy()
        QZ = self.dataset[f"rh_{finger}_qz"].to_numpy()

        T = []
        for x, y, z, qw, qx, qy, qz in zip(X, Y, Z, QW, QX, QY, QZ):
            T.append(make_tf(pos=[x, y, z], ori=[qw, qx, qy, qz]))
        return T

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_MJ_SIM / "scenes/empty.xml")
        scene = mjcf.from_path(_XML_SCENE)

        _XML_RH56DFTP_2R = (
            _MJ_SIM
            / "assets/4ne1_g-10000_primitiv-kinematic_rev.C/RH56DFTP/RH56DFTP_2R_new.xml"
        )
        # _XML_RH56DFTP_2R = _MJ_SIM / "assets/shadow_hand/left_hand.xml"
        rh56dftp_2r = mjcf.from_path(_XML_RH56DFTP_2R)

        # base = rh56dftp_2r.worldbody.find("body", "rh_forearm")
        # base = rh56dftp_2r.worldbody.find("body", "lh_forearm")
        base = rh56dftp_2r.worldbody.find("body", "RH56DFTP_2R")

        base.gravcomp = "1"

        base.add("joint", name="x", type="slide", axis="1 0 0", range="-1 1")
        base.add("joint", name="y", type="slide", axis="0 1 0", range="-1 1")
        base.add("joint", name="z", type="slide", axis="0 0 1", range="-1 1")

        base.add("joint", name="roll", type="hinge", axis="1 0 0", range="-3.14 3.14")
        base.add("joint", name="pitch", type="hinge", axis="0 1 0", range="-3.14 3.14")
        base.add("joint", name="yaw", type="hinge", axis="0 0 1", range="-3.14 3.14")

        # site names

        # bns = [f"{fn}_tip" for fn in self.fingers_abb]
        finger_tip_body_names = [
            "right_thumb_4",
            "right_index_2",
            "right_middle_2",
            "right_ring_2",
            "right_little_2",
        ]
        # bns = [f"lh_{fn}distal" for fn in self.fingers_abb]
        for fn, bn in zip(self.fingers, finger_tip_body_names):
            distal_body = rh56dftp_2r.worldbody.find("body", bn)
            distal_body.add("site", name=fn, pos="0 0 0.025")

        actuators = rh56dftp_2r.actuator.all_children()

        a_x = rh56dftp_2r.actuator.add(
            "position", name="x", joint="x", kp="1000", kv="100"
        )
        a_y = rh56dftp_2r.actuator.add(
            "position", name="y", joint="y", kp="1000", kv="100"
        )
        a_z = rh56dftp_2r.actuator.add(
            "position", name="z", joint="z", kp="1000", kv="100"
        )

        a_roll = rh56dftp_2r.actuator.add(
            "position",
            name="roll",
            joint="roll",
            kp="1000",
            kv="100",
            ctrlrange="-3.14 3.14",
        )
        a_pitch = rh56dftp_2r.actuator.add(
            "position",
            name="pitch",
            joint="pitch",
            kp="1000",
            kv="100",
            ctrlrange="-3.14 3.14",
        )
        a_yaw = rh56dftp_2r.actuator.add(
            "position",
            name="yaw",
            joint="yaw",
            kp="1000",
            kv="100",
            ctrlrange="-3.14 3.14",
        )
        actuators.append(a_x)
        actuators.append(a_y)
        actuators.append(a_z)
        actuators.append(a_roll)
        actuators.append(a_pitch)
        actuators.append(a_yaw)

        base.pos = [0, 0, 0.5]

        hand = scene.attach(rh56dftp_2r)
        # hand.add("freejoint")
        # hand

        # load in obj
        han_eco_mod_6 = mjcf.from_file(_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml")

        han_eco_mod_6 = scene.attach(han_eco_mod_6)

        han_eco_mod_6.add("freejoint")

        scene.worldbody.add("body", name="wrist", mocap="true").add(
            "geom", name="wrist", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="thumb_target", mocap="true").add(
            "geom", name="thumb_target", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="first_target", mocap="true").add(
            "geom", name="first_target", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="middle_target", mocap="true").add(
            "geom", name="middle_target", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="ring_target", mocap="true").add(
            "geom", name="ring_target", size="0.01", contype="0", conaffinity="0"
        )
        scene.worldbody.add("body", name="little_target", mocap="true").add(
            "geom", name="little_target", size="0.01", contype="0", conaffinity="0"
        )

        m = mj.MjModel.from_xml_string(scene.to_xml_string(), scene.get_assets())
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def plot_fingers(self, i: int, model, data) -> None:
        if i >= len(list(self.fingers_traj.values())[0]):
            return
        for fn, traj in self.fingers_traj.items():
            set_pose(model, data, fn, ObjType.BODY, traj[i])

    def plot_prop(self, i: int, model, data) -> None:
        if i >= len(self.prop_pose):
            return
        for T in self.prop_pose:
            set_pose(model, data, "han_eco_mod_6/", ObjType.JOINT, T)

    def spin(self, ss: SimSync):
        i = 0

        #  get pose of sites
        # set pose of mocap to sites, track mocaps

        site_poses = [
            get_pose(self.model, self.data, f"{self.robot_name}/{fn}_tip", ObjType.SITE)
            for fn in self.fingers_abb
        ]
        for fn, T in zip(self.fingers, site_poses):
            set_pose(self.model, self.data, fn, ObjType.BODY, T)

        act = [
            jnt2act(self.model, int(jid))
            for jid in np.array(self.robot_info.joint_indxs).flatten()
        ]

        while True:
            for finger, task in zip(self.fingers, self.finger_tasks):
                task.set_target(mink.SE3.from_mocap_name(self.model, self.data, finger))

            vel = mink.solve_ik(
                self.ik_conf,
                self.ik_tasks,
                self.model.opt.timestep,
                self.solver,
                1e-5,
                # self.ik_conf, self.ik_tasks, self.model.opt.timestep, self.solver, 1e-5
            )

            q = self.ik_conf.integrate(vel, self.model.opt.timestep)
            self.data.qpos = q

            ss.step()
            i += 1

    def spin2(self, ss: SimSync):
        t = 0
        while True:
            # Update task target.
            for finger, task in zip(self.fingers, self.finger_tasks):
                # print(
                #     mink.SE3.from_mocap_name(self.model, self.data, f"{finger}_target")
                # )
                # print(task.frame_name, f"{finger}_target")
                task.set_target(
                    mink.SE3.from_mocap_name(self.model, self.data, f"{finger}_target")
                )

            vel = mink.solve_ik(
                self.ik_conf, self.ik_tasks, self.rate.dt, self.solver, 1e-5
            )
            q = self.ik_conf.integrate(vel, self.rate.dt)
            self.data.qpos = q

            # self.ik_conf.integrate_inplace(vel, rate.dt)
            # mj.mj_camlight(self.model, self.data)

            # Visualize at fixed FPS.
            # viewer.sync()
            self.rate.sleep()
            t += self.dt

            ss.step()

    def kc(self, key: int) -> None:
        if key is glfw.KEY_SPACE:
            self.i += 1

    def get_o(self, data: mj.MjData, model: mj.MjModel) -> list:
        for tna in self.tip_names:
            dist, p1, p2 = get_geom_distance(
                data, model, "han_eco_mod_6/han_eco_mod_6", tna
            )
            v = p1 - p2
            if dist < 1e-6:
                in_contact = True

    def get_a(self, data: mj.MjData, model: mj.MjModel) -> list:
        pass

    def get_a(self, data: mj.MjData) -> list: ...

    def run(
        self,
        data: mj.MjData,
        model: mj.MjModel,
        limit_cycle_time: bool = True,
        show_left_ui: bool = True,
        show_right_ui: bool = True,
        dyn: bool = True,
    ) -> None:
        self.ik_tasks = [self.posture_task, *self.finger_tasks]
        self.solver = "daqp"

        self.posture_task.set_target_from_configuration(self.ik_conf)

        for finger in self.fingers:
            mink.move_mocap_to_frame(
                model=model,
                data=data,
                mocap_name=f"{finger}_target",
                frame_name=f"{self.robot_name}/{finger}",
                frame_type="site",
            )

        self.rate = RateLimiter(frequency=500.0, warn=False)
        self.dt = self.rate.dt
        t = 0
        t = 0
        act = [jnt2act(model, jid) for jid in self.robot_info.joint_ids]

        self.plot_prop(self.i, model, data)
        set_pose(
            model,
            data,
            "han_eco_mod_6/",
            ObjType.JOINT,
            sm.SE3.Tz(-0.05) @ self.prop_pose[0],
        )

        log = {
            "o": [],
            "a": [],
        }

        with mujoco.viewer.launch_passive(
            model=model,
            data=data,
            show_left_ui=show_left_ui,
            show_right_ui=show_right_ui,
            key_callback=self.kc,
        ) as viewer:
            while viewer.is_running():
                step_start = time.time()

                # place prop in pose
                # self.plot_prop(self.i, model, data)

                # set finger poses
                self.plot_fingers(self.i, model, data)

                for finger, task in zip(self.fingers, self.finger_tasks):
                    task.set_target(
                        mink.SE3.from_mocap_name(model, data, f"{finger}_target")
                    )

                vel = mink.solve_ik(
                    self.ik_conf, self.ik_tasks, self.rate.dt, self.solver, 1e-5
                )
                q = self.ik_conf.integrate(vel, self.rate.dt)
                # print(len(q), model.nq)
                q_robot = q[self.robot_info.joint_indxs]

                for i, a in enumerate(act):
                    data.actuator(a).ctrl = q_robot[i]

                # Visualize at fixed FPS.
                # viewer.sync()
                self.rate.sleep()
                t += self.dt

                o = self.get_o(data, model)

                if dyn:
                    # step simulation one time step
                    mj.mj_step(model, data)
                else:
                    # The minimal function call required to get updated frame transforms is
                    # mj_kinematics. An extra call to mj_comPos is required for updated Jacobians.
                    mj.mj_kinematics(model, data)
                    mj.mj_comPos(model, data)
                    if model.neq > 0:
                        mj.mj_makeConstraint(model, data)

                viewer.sync()

                # Rudimentary time keeping, will drift relative to wall clock.
                if limit_cycle_time:
                    time_until_next_step = model.opt.timestep - (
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
    sim.run(
        dyn=True,
        limit_cycle_time=False,
        data=sim.ik_conf.data,
        model=sim.ik_conf.model,
    )
