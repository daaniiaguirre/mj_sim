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
        rgba=[253 / 255, 162 / 255, 149 / 255, 1],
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


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin]

    def init(self):
        # root
        _MJ_SIM = Path(__file__).parent.parent
        spec = mj.MjSpec().from_file(str(_MJ_SIM / "assets/props/string_scene.xml"))
        spec_needle = mj.MjSpec().from_file(
            str(_MJ_SIM / "assets/surgical_robotics/needle.xml")
        )
        spec_phantom = mj.MjSpec()

        test_specs = mj.MjSpec().from_file(
            (_MJ_SIM / "assets/HARTING/han_eco_mod_6.xml").as_posix()
        )

        # spec_phantom = mj.MjSpec().from_file(
        #     str(_MJ_SIM / "assets/surgical_robotics/phantom.xml")
        # )

        string_body: mj.MjsBody = spec.body("string")

        string_attachment_frame = string_body.add_frame(
            name="attachment_frame",
            pos=string_body.pos,
            euler=np.array([0, 0, -np.pi]),
            # name="attachment_frame", pos=string_body.pos, quat=string_body.quat
        )

        needle_scale = 3

        for mesh in spec_needle.meshes:
            mesh.scale = [needle_scale, needle_scale, needle_scale]

        needle_body: mj.MjsBody = spec_needle.body("needle")
        needle_body.pos += np.array([0.0095, 0, 0]) * needle_scale

        pts = np.random.uniform(0, 0.3, size=(10, 3)) + np.array([0, 0, 0.5])

        for i, pt in enumerate(pts):
            _body = spec.worldbody.add_body(name=f"pt_{i}", mocap=True, pos=pt)
            _body.add_geom(
                name=f"pt_{i}",
                type=mj.mjtGeom.mjGEOM_SPHERE,
                size=(0.01,) * 3,
                rgba=[0.8, 0, 0, 0.5],
                contype=0,
                conaffinity=0,
            )

        # debug = spec.worldbody.add_body(
        #     name="debug", pos=[0.03, 0.03, 0.02], mocap=True
        # )
        # debug.add_geom(name="debug", size=[0.01, 0.01, 0.01])

        sbf = spec.worldbody.add_body(name="sbf", pos=[0, 0, 0], mocap=True)
        sbf.add_geom(
            name="sbf",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=(0.2,) * 3,
            rgba=[0, 0.8, 0, 0.3],
            contype=0,
            conaffinity=0,
        )

        # spec.detach_body(needle_body)
        string_attachment_frame.attach_body(needle_body, "", "")

        # load in phantom
        phantom_body = add_phantom(spec_phantom)
        phantom_frame = spec.worldbody.add_frame(name="phantom", pos=[0, 0, 0.1])
        phantom_frame.attach_body(phantom_body)

        test_frame = spec.worldbody.add_frame(name="test", pos=[0, 1, 0.1])
        test_frame.attach_body(test_specs.body("han_eco_mod_6"))

        # da_vinci_frame = mj.MjsFrame = spec.worldbody.add_frame(
        #     name="da_vinci", pos=[1, 1, 1]
        # )

        # da_vinci_body: mj.MjsBody = spec_da_vinci.body("yaw_link")

        # print(spec_da_vinci.to_xml())

        # print(da_vinci_body)

        # da_vinci_frame.attach_body(da_vinci_body)

        m = spec.compile()
        d = mj.MjData(m)
        return m, d

    def spin(self, ss: SimSync):
        while True:
            # input()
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
