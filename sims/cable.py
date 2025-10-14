from pathlib import Path
from typing import Optional, Union

import glfw
import mujoco as mj
import numpy as np
from dm_control import mjcf

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    RobotInfo,
    get_contact_states,
)

# https://github.com/google-deepmind/mujoco/blob/main/model/flex/bunny_with_uv.xml


def parse_obj(obj_file_path):
    vertices = []
    faces = []

    with open(obj_file_path, "r") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue

            parts = line.split()

            if parts[0] == "v":
                vertices.append(list(map(float, parts[1:4])))
            elif parts[0] == "f":
                face = []
                for part in parts[1:]:
                    # Handle cases like "1", "1/2", or "1/2/3"
                    v = part.split("/")[0]
                    face.append(int(v) - 1)  # Convert to 0-based index

                # Triangulate N-gons on the fly
                if len(face) > 3:
                    for i in range(1, len(face) - 1):
                        faces.append([face[0], face[i], face[i + 1]])
                else:
                    faces.append(face)

    return np.array(vertices), np.array(faces)


def add_cable(
    spec: mj.MjSpec,
    name="needle",
    pos=[0, 0, 0],
    scale=1,
    density=8000,
) -> mj.MjsBody:
    """Add surgical needle to the spec."""
    # Load needle mesh
    vertices, faces = parse_obj("assets/surgical_robotics/assets/NeedleCollision.OBJ")

    # Add mesh to spec
    spec.add_mesh(
        name=name,
        uservert=vertices.flatten(),
        userface=faces.flatten(),
        scale=[scale] * 3,
        # plugin=mj.mjtGeom.mjGEOM_SDF,
    )

    # quat = np.array([1, 0, 0, 0])
    euler = np.array([1.57, 1.57, 0])

    # Create needle body
    body = spec.worldbody.add_body(name=name, pos=pos, euler=euler)

    # Add geom with surgical needle properties
    # spec.add_plugin(plugin_name="mujoco.sdf.sdflib", active=True)
    # quit()

    body.add_geom(
        pos=np.array([0.0095, 0, 0]) * scale,
        # euler=[1.57, 1.57, 1.57],
        meshname=name,
        type=mj.mjtGeom.mjGEOM_SDF,
        # mesh="test",
        # plugin=mj.mjtObj.mjOBJ_PLUGIN,
        # type=mj.mjtGeom.mjGEOM_MESH,
        rgba=[0.9, 0.9, 0.95, 1],
        density=density,
        solref=[0.02, 1],
        solimp=[0.9, 0.95, 0.001, 0.5, 2],
        friction=[0.1, 0.005, 0.0001],
    )

    base_mean_pos = np.array([-9.56600000e-03, 4.38166667e-04, 9.76666667e-05]) * scale
    # body.add_frame(name="base", pos=base_mean_pos)
    body.add_site(name="base", pos=base_mean_pos, group=4)

    tip_vertex_pos = np.array([6.633e-03, 6.856e-03, 3.600e-05]) * scale
    body.add_site(name="tip", pos=tip_vertex_pos, group=4)

    return body


def add_phantom(
    spec: mj.MjSpec,
    name="phantom",
    pos=[0, 0, 0],
    scale=1,
    density=8000,
) -> mj.MjsBody:
    """Add surgical needle to the spec."""
    # Load needle mesh
    vis_vertices, vis_faces = parse_obj("assets/surgical_robotics/assets/phantom.OBJ")
    coll_vertices, coll_faces = parse_obj(
        "assets/surgical_robotics/assets/phantom_1_pct.obj"
    )

    # Add mesh to spec
    spec.add_mesh(
        name="vis_" + name,
        uservert=vis_vertices.flatten(),
        userface=vis_faces.flatten(),
        scale=[scale] * 3,
    )
    spec.add_mesh(
        name="coll" + name,
        uservert=coll_vertices.flatten(),
        userface=coll_faces.flatten(),
        scale=[scale] * 3,
    )

    # quat = np.array([1, 0, 0, 0])
    euler = np.array([0, 0, 0])

    # Create phantom
    body = spec.worldbody.add_body(name=name, pos=pos, euler=euler)

    # Add visualization geom to phantom
    body.add_geom(
        pos=np.array([0, 0, 0]) * scale,
        meshname="vis_" + name,
        type=mj.mjtGeom.mjGEOM_MESH,
        rgba=[0.9, 0.9, 0.95, 1],
        density=density,
        solref=[0.02, 1],
        solimp=[0.9, 0.95, 0.001, 0.5, 2],
        friction=[0.1, 0.005, 0.0001],
        conaffinity=0,
        contype=0,
    )
    body.add_geom(
        pos=np.array([0, 0, 0]) * scale,
        meshname="coll" + name,
        # type=mj.mjtGeom.mjGEOM_SDF,
        type=mj.mjtGeom.mjGEOM_MESH,
        rgba=[0.9, 0.9, 0.95, 1],
        density=density,
        solref=[0.02, 1],
        solimp=[0.9, 0.95, 0.001, 0.5, 2],
        friction=[0.1, 0.005, 0.0001],
        group=4,
        # softbody
    )

    return body


def get_specs_mesh(
    spec: mj.MjSpec,
    input_path: Union[Path, str],
    convex_mesh_path: Optional[Union[str, Path]] = None,
    convex: bool = True,
    scale: float = 1,
    pos: np.ndarray = np.array([0, 0, 0]),
    euler: np.ndarray = np.array([0, 0, 0]),
    density: float = 1,
) -> mj.MjsBody:
    if isinstance(input_path, str):
        input_path = Path(input_path)
    if isinstance(convex_mesh_path, str):
        convex_mesh_path = Path(convex_mesh_path)

    object_name = input_path.stem

    body = spec.worldbody.add_body(name=object_name, pos=pos, euler=euler)

    vertices, faces = parse_obj(input_path)

    if not convex:
        # spec.add_plugin(plugin_name="mujoco.sdf.sdflib", active=True)
        coll_vertices, coll_faces = parse_obj(convex_mesh_path)

        coll_object_name = "coll_" + object_name

        spec.add_mesh(
            name=coll_object_name,
            uservert=coll_vertices.flatten(),
            userface=coll_faces.flatten(),
            scale=[scale] * 3,
        )
        body.add_geom(
            meshname=coll_object_name,
            type=mj.mjtGeom.mjGEOM_SDF,
            density=density,
            solref=[0.02, 1],
            solimp=[0.9, 0.95, 0.001, 0.5, 2],
        )

    spec.add_mesh(
        name=object_name,
        uservert=vertices.flatten(),
        userface=faces.flatten(),
        scale=[scale] * 3,
    )

    body.add_geom(
        name=object_name,
        pos=pos,
        meshname=object_name,
        type=mj.mjtGeom.mjGEOM_MESH,
        rgba=[0.9, 0.9, 0.95, 1],
        density=density,
    )
    return body


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin]

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent
        spec = mj.MjSpec().from_file(str(_MJ_SIM / "assets/props/string_scene.xml"))
        spec_comp_1 = mj.MjSpec()
        spec_comp_2 = mj.MjSpec()

        string_body: mj.MjsBody = spec.body("string")

        string_attachment_frame = string_body.add_frame(
            name="attachment_frame",
            pos=string_body.pos,
        )

        comp_1 = get_specs_mesh(
            spec_comp_1,
            "assets/HARTING/assets/19000005194_100576958MOD000G.obj",
            scale=0.001,
            euler=np.array([0, np.pi, 0]),
        )
        comp_2 = get_specs_mesh(
            spec_comp_2,
            "assets/HARTING/assets/19300240427_100110549MOD000C.obj",
            scale=0.001,
            pos=np.array([0, -0.028, 0]),
        )

        string_attachment_frame.attach_body(comp_1, "", "")
        string_attachment_frame.attach_body(comp_2, "", "")

        # # load in phantom
        # phantom_body = add_phantom(spec_phantom)

        # phantom_frame = spec.worldbody.add_frame(name="phantom", pos=[0, 0, 0.1])

        # phantom_frame.attach_body(phantom_body)

        # debug = spec.worldbody.add_body(name="debug", pos=[0.2, 0, 0], mocap=True)
        # debug.add_geom(name="debug", size=[0.01, 0.01, 0.01])

        m = spec.compile()
        d = mj.MjData(m)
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
    sim.run(show_left_ui=False, show_right_ui=False)
