import jax
import mujoco
import mujoco as mj
import pandas as pd
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from etils import epath
from jax import numpy as jp
from mujoco import mjx

from robots import Twof85
from utils.mj import (
    ObjType,
    get_contact_states,
    get_names,
    get_number_of,
    get_pose,
    id2name,
    load_keyframe,
)
from utils.physics import amperes_law


class CableWeavingPrimitive(PipelineEnv):
    def __init__(
        self,
        **kwargs,
    ):
        path = epath.Path(epath.resource_path("mujoco")) / ("mjx/test_data/humanoid")
        self.mj_model = mujoco.MjModel.from_xml_path((path / "humanoid.xml").as_posix())
        self.mj_model.opt.solver = mujoco.mjtSolver.mjSOL_CG
        self.mj_model.opt.iterations = 6
        self.mj_model.opt.ls_iterations = 6

        sys = mjcf.load_model(self.mj_model)

        physics_steps_per_control_step = 5
        kwargs["n_frames"] = kwargs.get("n_frames", physics_steps_per_control_step)
        kwargs["backend"] = "mjx"

        super().__init__(sys, **kwargs)

        self.twof85 = Twof85(sys.mj_model, sys.mj_model)

        self.spec = {
            "o0": {"name": "wire_washer_3", "dir": "ccw"},
            "o1": {"name": "wire_washer_2", "dir": "cw"},
            "o2": {"name": "wire_washer_1", "dir": "ccw"},
        }

        self.d_min = 5
        self.d_max = 15
        self.which_spec = 0

        def load_ref_data(ref_path: str = "data/tmp/ref.json"):
            ref_data = pd.read_json(ref_path)
            ref_data = jp.array([ref_data["x"], ref_data["y"]])
            ref1 = ref_data[:, 100:250]
            ref2 = ref_data[:, 300:400]
            ref3 = ref_data[:, 500:600]
            return [ref1, ref2, ref3]

        self.reference_paths = load_ref_data()

        self.episode_timeout = 500
        self._reset_noise_scale = 1e-2

    def init() -> mj.MjModel:
        pass

    def reset(self, rng: jp.ndarray) -> State:
        """Resets the environment to an initial state."""
        rng, rng1, rng2 = jax.random.split(rng, 3)

        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self.sys.qpos0 + jax.random.uniform(
            rng1, (self.sys.nq,), minval=low, maxval=hi
        )
        qvel = jax.random.uniform(rng2, (self.sys.nv,), minval=low, maxval=hi)

        data = self.pipeline_init(qpos, qvel)

        obs = self._get_obs(data, jp.zeros(self.sys.nu))
        reward, done, zero = jp.zeros(3)
        metrics = {
            "forward_reward": zero,
            "reward_linvel": zero,
            "reward_quadctrl": zero,
            "reward_alive": zero,
            "x_position": zero,
            "y_position": zero,
            "distance_from_origin": zero,
            "x_velocity": zero,
            "y_velocity": zero,
        }
        return State(data, obs, reward, done, metrics)

    def _reset(self, data: mjx.Data, rng: jp.ndarray) -> State:
        rng, rng1, rng2 = jax.random.split(rng, 3)
        low, hi = -self._reset_noise_scale, self._reset_noise_scale

        # get the number of keys (init states)
        n_key_frames = get_number_of(self.mj_model, ObjType.KEY)

        # pick an init state (s0) at random
        keyframe_id = jp.random.randint(0, n_key_frames)

        # NOTE: Comment this out as it ensures consistent s0
        keyframe_id = 0

        # select the primitive parameters based on the s0
        self.which_spec = keyframe_id

        # get the s0 name
        keyframe_name = id2name(self.mj_model, keyframe_id)

        # load s0
        load_keyframe(self.mj_model, data, keyframe_name, log=False)

        # generate a small amount of noise and add is to the current qpos for state randomization
        qpos = self.sys.qpos + jax.random.uniform(
            rng1, (self.sys.nq,), minval=low, maxval=hi
        )
        # generate a small amount of noise and add is to the current qvel for derivative state randomization
        qvel = self.sys.qvel + jax.random.uniform(
            rng1, (self.sys.nq,), minval=low, maxval=hi
        )

        # get the data corresponding to this qpos and qvel
        data = self.pipeline_init(qpos, qvel)

        # get the initial observation fromm

        # reset robot dmp
        robot.dmp.reset()

        # generate opp based on args.which_spec for the correct primitive direction
        Traj = opp(
            robot=robot,
            h=args.h,
            delta=args.delta,
            theta=args.theta,
            obs_name=args.spec[args.which_spec]["o"],
            dir=args.spec[args.which_spec]["dir"],
        )

        # load the trajectory into the dmp
        robot.dmp.load(Traj=Traj, dt=args.dt)

        # return the observation form s0 i.e. o0
        return obs(args, robot), {}

    def step(self, state: State, action: jp.ndarray) -> State:
        """Runs one timestep of the environment's dynamics."""
        data0 = state.pipeline_state
        data = self.pipeline_step(data0, action)

        com_before = data0.subtree_com[1]
        com_after = data.subtree_com[1]
        velocity = (com_after - com_before) / self.dt
        forward_reward = self._forward_reward_weight * velocity[0]

        min_z, max_z = self._healthy_z_range
        is_healthy = jp.where(data.q[2] < min_z, 0.0, 1.0)
        is_healthy = jp.where(data.q[2] > max_z, 0.0, is_healthy)
        if self._terminate_when_unhealthy:
            healthy_reward = self._healthy_reward
        else:
            healthy_reward = self._healthy_reward * is_healthy

        ctrl_cost = self._ctrl_cost_weight * jp.sum(jp.square(action))

        obs = self._get_obs(data, action)

        reward = forward_reward + healthy_reward - ctrl_cost
        done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0
        state.metrics.update(
            forward_reward=forward_reward,
            reward_linvel=forward_reward,
            reward_quadctrl=-ctrl_cost,
            reward_alive=healthy_reward,
            x_position=com_after[0],
            y_position=com_after[1],
            distance_from_origin=jp.linalg.norm(com_after),
            x_velocity=velocity[0],
            y_velocity=velocity[1],
        )

        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done)

    def _step(self, state: State, action: jp.ndarray) -> State:
        data0 = state.pipeline_state

        data = self.pipeline_step(data0, action)

        com_before = data0.subtree_com[1]
        com_after = data.subtree_com[1]
        velocity = (com_after - com_before) / self.dt
        forward_reward = self._forward_reward_weight * velocity[0]

        min_z, max_z = self._healthy_z_range
        is_healthy = jp.where(data.q[2] < min_z, 0.0, 1.0)
        is_healthy = jp.where(data.q[2] > max_z, 0.0, is_healthy)
        if self._terminate_when_unhealthy:
            healthy_reward = self._healthy_reward
        else:
            healthy_reward = self._healthy_reward * is_healthy

        ctrl_cost = self._ctrl_cost_weight * jp.sum(jp.square(action))

        obs = self._get_obs(data, action)

        reward = forward_reward + healthy_reward - ctrl_cost
        done = 1.0 - is_healthy if self._terminate_when_unhealthy else 0.0
        state.metrics.update(
            forward_reward=forward_reward,
            reward_linvel=forward_reward,
            reward_quadctrl=-ctrl_cost,
            reward_alive=healthy_reward,
            x_position=com_after[0],
            y_position=com_after[1],
            distance_from_origin=jp.linalg.norm(com_after),
            x_velocity=velocity[0],
            y_velocity=velocity[1],
        )

        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done)

    def __get_local_cable_pts(
        self, data: mjx.Data, d_min: int, d_max: int
    ) -> list[list[float]]:
        """
        Get local cable points.

        Parameters:
        - wire_sim: The simulation object.
        - d_min (int): Minimum distance.
        - d_max (int): Maximum distance.

        Returns:
        - list[list[float]]: Local cable points.
        """
        # find the poses of all the cable geometries
        all_geom_names = get_names(self.mj_model, ObjType.GEOM)
        cable_names = [gn for gn in all_geom_names if "cable" in gn]
        cable_poses = [
            get_pose(self.mj_model, data, cn, ObjType.GEOM) for cn in cable_names
        ]

        # get gripper ee pose
        T_w_tcp = self.twof85.get_ee_pose()

        # compute the euclidean distance between each cable segment and the tcp
        dT = [jp.linalg.norm(cp.t - T_w_tcp.t) for cp in cable_poses]

        # determine the index of the cable segment closest to the tcp
        idT = jp.argmin(dT)

        cnsoi_high = jp.clip(idT + d_max, a_min=0, a_max=len(cable_names) + 1)
        cnsoi_low = jp.clip(idT - d_min, a_min=0, a_max=len(cable_names) + 1)
        cnsoi = cable_names[cnsoi_low:cnsoi_high]

        # Ensure the length of cnsoi is 20
        required_length = d_min + d_max
        current_length = len(cnsoi)

        if current_length < required_length:
            # Calculate the number of zero vectors to add
            zeros_to_add = required_length - current_length
            zeros = [[0, 0, 0]] * zeros_to_add

            cnsoi = [get_pose(self.mj_model, data, cnoi).t for cnoi in cnsoi]

            # Append zeros on the left if idT < d_min
            if idT < d_min:
                cnsoi = zeros + cnsoi
            # Append zeros on the right if idT > len(cable_names) - d_max
            elif idT > len(cable_names) - d_max:
                cnsoi = cnsoi + zeros

        return jp.array(cnsoi)

    def __get_local_cable_name(self, data):
        # find the poses of all the cable geometries
        all_geom_names = get_names(self.mj_model, ObjType.GEOM)
        cable_names = [gn for gn in all_geom_names if "cable" in gn]
        cable_poses = [
            get_pose(self.mj_model, data, cn, ObjType.GEOM) for cn in cable_names
        ]

        # get gripper ee pose
        T_w_tcp = self.twof85.get_ee_pose()

        # compute the euclidean distance between each cable segment and the tcp
        dT = [jp.linalg.norm(cp.t - T_w_tcp.t) for cp in cable_poses]

        # determine the index of the cable segment closest to the tcp
        idT = jp.argmin(dT)

        return cable_names[idT]

    def done(self, data: mjx.Data) -> bool:
        """
        Placeholder function.

        Returns:
            bool: A boolean value.
        """

        timeout = data.time > self.episode_timeout

        # has the cable been dropped
        has_dropped = self.__is_dropped(data)

        # is cable below
        csoi = self.__get_cs_of_interest(data)
        T_w_csoi = get_pose(self.mj_model, data, csoi, ObjType.GEOM)
        T_w_obstacle = get_pose(
            self.mj_model, data, self.spec[self.which_spec]["o"], ObjType.GEOM
        )
        p_obstacle = T_w_obstacle.t
        is_cable_below = p_obstacle[2] > T_w_csoi.t[2]

        # same homotopy class
        reference_path = self.reference_paths[self.which_spec]
        cable_path = self.__get_local_cable_pts(data, self.d_min, self.d_max)[:, :2].T
        I_wire = 10
        fused_paths = self.__fuse_curves(reference_path, cable_path).T
        I_fused_paths = amperes_law(fused_paths, I_wire, p_obstacle[:2])

        curves_enclose_obs = (I_wire - I_fused_paths) < I_wire / 2.0
        same_homotopy_class = not curves_enclose_obs

        success = same_homotopy_class and is_cable_below
        failure = has_dropped or timeout

        done = success or failure

        return done

    def __is_dropped(self, data: mj.MjData, buffer: float = 0.01):
        def in_grasp(data: mj.MjData) -> bool:
            csoi_name = self.__get_local_cable_name(data)
            t_w_csoi = get_pose(self.mj_model, data, csoi_name, ObjType.GEOM).t
            t_w_wcp = self.twof85.get_ee_pose().t
            dT = jp.linalg.norm(t_w_csoi - t_w_wcp)

            twof85_pad_width = 0.022  # m
            twof85_pad_height = 0.0375  # m
            radius = (
                jp.linalg.norm([twof85_pad_width / 2.0, twof85_pad_height / 2.0])
                + buffer
            )
            return radius > dT

        return not in_grasp(data)

    def __get_cs_of_interest(self, data: mjx.Data) -> str:
        # find the poses of all the cable geometries
        all_geom_names = get_names(self.mj_model, ObjType.GEOM)
        cable_names = [gn for gn in all_geom_names if "cable" in gn]
        cable_poses = [
            get_pose(self.mj_model, data, cn, ObjType.GEOM) for cn in cable_names
        ]

        # get gripper ee pose
        T_w_tcp = self.twof85.get_ee_pose()

        # compute the euclidean distance between each cable segment and the tcp
        dT = [jp.linalg.norm(cp.t - T_w_tcp.t) for cp in cable_poses]

        # determine the index of the cable segment closest to the tcp
        idT = jp.argmin(dT)

        # return the name of the cable segment closest to the tcp
        return cable_names[idT]

    def reward(self, data) -> float:
        def r_grasp() -> float:
            r_max = 10
            csoi_pose = get_pose(self.mj_model, data, self.__get_cs_of_interest(data))
            d = jp.linalg.norm(csoi_pose.t - self.twof85.get_ee_pose().t)
            twof85_pad_width = 0.022  # m
            twof85_pad_height = 0.0375  # m
            R = jp.linalg.norm([twof85_pad_width / 2.0, twof85_pad_height / 2.0]) + 0.01
            s = 200
            w = 0.8 * R
            return r_max * jp.exp(-jp.exp((-s * (d - w / 2))))

        def r_class() -> float:
            T_w_obstacle = get_pose(
                self.mj_model, data, self.spec[self.which_spec]["o"], ObjType.GEOM
            )
            p_obstacle = T_w_obstacle.t
            reference_path = self.reference_paths[self.which_spec]
            cable_path = self.__get_local_cable_pts(data, self.d_min, self.d_max)[
                :, :2
            ].T
            I_wire = 10
            fused_paths = self.__fuse_curves(reference_path, cable_path).T
            I_fused_paths = amperes_law(fused_paths, I_wire, p_obstacle[:2])
            return 1 / (max(I_fused_paths, 0.1))

        def r_wrench() -> float:
            l_in_contact, css_l = get_contact_states(self.mj_model, data, "left_pad")
            r_in_contact, css_r = get_contact_states(self.mj_model, data, "right_pad")

            # no contact
            if not l_in_contact and not r_in_contact:
                return 0

            # right pad only contact
            if r_in_contact and not l_in_contact:
                return -jp.mean([jp.mean(cs.wrench) for cs in css_r])

            # left pad only contact
            if l_in_contact and not r_in_contact:
                return -jp.mean([jp.mean(cs.wrench) for cs in css_l])

            # both pads contact
            mu_css_l = jp.mean([jp.mean(cs.wrench) for cs in css_l])
            mu_css_r = jp.mean([jp.mean(cs.wrench) for cs in css_r])

            return -jp.mean([mu_css_l, mu_css_r])

        r = r_grasp() + r_class() + r_wrench()
        return r

    def _get_obs(self, data: mjx.Data, action: jp.ndarray) -> jp.ndarray:
        """
        Placeholder function.

        Returns:
            np.ndarray: An array.
        """

        # observation space [ *[all cable segment points of interest], *[obstacle of interest]     ]
        o = []
        cable_pts = self.__get_local_cable_pts(data, self.d_min, self.d_max)

        flat_cp = [item for sublist in cable_pts for item in sublist]

        flat_pp = get_pose(
            self.mj_model, data, self.spec[self.which_spec]["o"], ObjType.GEOM
        ).t

        o.extend(flat_cp)
        o.extend(flat_pp)

        return jp.array(o, dtype=jp.float32)

    def __fuse_curves(self, curve_1: jp.ndarray, curve_2: jp.ndarray) -> jp.ndarray:
        x = jp.append(curve_1[0], curve_2[0])
        y = jp.append(curve_1[1], curve_2[1])
        x = jp.append(x, x[0])
        y = jp.append(y, y[0])
        return jp.array([x, y])
