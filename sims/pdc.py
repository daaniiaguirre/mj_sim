from pathlib import Path
from typing import List, Tuple, Union

import glfw
import mujoco as mj
import numpy as np
import open3d as o3d
from dm_control import mjcf

from robots.base_robot import BaseRobot
from sims import BaseSim
from sims.base_sim import SimSync
from utils.mj import (
    RobotInfo,
    get_contact_states,
)
from utils.mjs import mesh


def decimate_mesh_advanced(
    mesh, decimation_ratio=0.5, method="quadric", preserve_volume=True, max_error=None
):
    """
    Advanced mesh decimation with multiple methods.

    Args:
        mesh: Open3D mesh object or path to .obj file
        decimation_ratio: Target ratio of triangles to keep (0-1)
        method: 'quadric' or 'clustering'
        preserve_volume: Whether to try to preserve volume (quadric method)
        max_error: Maximum allowed error (quadric method), None for automatic

    Returns:
        Decimated Open3D mesh object and statistics
    """
    # Load mesh if path is provided
    if isinstance(mesh, str):
        mesh = o3d.io.read_triangle_mesh(mesh)

    if not mesh.has_triangles():
        raise ValueError("Mesh must have triangles for decimation")

    original_triangles = len(mesh.triangles)
    target_triangles = max(1, int(original_triangles * decimation_ratio))

    stats = {
        "original_triangles": original_triangles,
        "target_triangles": target_triangles,
        "decimation_ratio": decimation_ratio,
    }

    if method == "quadric":
        # Quadric decimation (higher quality, slower)
        decimated_mesh = mesh.simplify_quadric_decimation(
            target_number_of_triangles=target_triangles,
            maximum_error=max_error,
            boundary_weight=1.0 if preserve_volume else 0.0,
        )

    elif method == "clustering":
        # Vertex clustering (faster, lower quality)
        voxel_size = np.sqrt(1.0 / decimation_ratio) * 0.01  # Approximate scaling
        decimated_mesh = mesh.simplify_vertex_clustering(voxel_size=voxel_size)

    else:
        raise ValueError("Method must be 'quadric' or 'clustering'")

    stats["final_triangles"] = len(decimated_mesh.triangles)
    stats["actual_ratio"] = stats["final_triangles"] / original_triangles
    stats["reduction_percent"] = (1 - stats["actual_ratio"]) * 100

    print(f"Original: {stats['original_triangles']} triangles")
    print(f"Target: {stats['target_triangles']} triangles")
    print(f"Final: {stats['final_triangles']} triangles")
    print(f"Reduction: {stats['reduction_percent']:.1f}%")

    return decimated_mesh, stats


def mjs_cable(
    model_name: str,
    prefix: str = "cable:",
    pos: str = "0 0 0",
    euler: str = "0 0 0",
    curve: str = "0 s 0",
    count: str = "10 1 1",
    twist: float = 60000.0,
    bend: float = 10000000.0,
    vmax: float = 0,
    size: str = "0.915 .1 4",
    mass: float = 0.00035,
    geom_type: str = "capsule",
    geom_size: str = "0.002",
    rgba: Union[list, np.ndarray] = [0.2, 0.2, 0.2, 1],
) -> mj.MjSpec:
    rgba = f"{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}"
    _XML = f"""
<mujoco model="{model_name}">
    <extension>
        <plugin plugin="mujoco.elasticity.cable"/>
    </extension>

    <worldbody>
    
        <body name="{model_name}" pos="{pos}" euler="{euler}">
            <composite prefix="{prefix}" type="cable" curve="{curve}" count="{count}" size="{size}" initial="none">
                <plugin plugin="mujoco.elasticity.cable">
                    <config key="twist" value="{twist}" />
                    <config key="bend" value="{bend}" />
                    <config key="vmax" value="{vmax}" />
                </plugin>
                <joint kind="main" damping="1e-2" armature="0.001" />
                <geom type="{geom_type}"
						size="{geom_size}"
						rgba="{rgba}"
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


def add_end_piece(cable_body: mj.MjsBody) -> None:
    if not mesh:
        cable_body.add_geom(
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.004, 0.001, 0.01],
            quat=[1, 0, 1, 0],
            pos=[0.005, 0, 0],
        )
        cable_body.add_geom(
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.002, 0.0035, 0.01],
            quat=[1, 0, 1, 0],
            pos=[0.01, 0, 0],
        )
        cable_body.add_geom(
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.004, 0.001, 0.01],
            quat=[1, 0, 1, 0],
            pos=[0.015, 0, 0],
        )
        cable_body.add_geom(
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            size=[0.002, 0.001, 0.01],
            quat=[1, 0, 1, 0],
            pos=[0.018, 0, 0],
        )


def load_mesh(path: Union[str, Path]) -> o3d.geometry.TriangleMesh:
    """Load mesh from file with validation."""
    mesh = o3d.io.read_triangle_mesh(str(path))

    if not mesh.has_vertices():
        raise ValueError(f"Mesh file {path} has no vertices")
    if not mesh.has_triangles():
        raise ValueError(f"Mesh file {path} has no triangles")

    print(
        f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles"
    )
    return mesh


def decimate_mesh(
    mesh: o3d.geometry.TriangleMesh, pct: float
) -> o3d.geometry.TriangleMesh:
    """Decimate mesh to reduce triangle count."""
    if pct >= 1.0:
        return mesh

    current_triangles = len(mesh.triangles)
    target_triangles = max(4, int(current_triangles * pct))  # At least 4 triangles

    print(f"Decimating mesh: {current_triangles} -> {target_triangles} triangles")
    mesh_simplified = mesh.simplify_quadric_decimation(target_triangles)

    return mesh_simplified


def extract_mesh_data(
    mesh: o3d.geometry.TriangleMesh,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract vertices and triangles from Open3D mesh."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=np.int32)
    return vertices, triangles


def add_mesh_to_spec(
    spec: mj.MjSpec,
    name: str,
    vertices: np.ndarray,
    triangles: np.ndarray,
    scale: float,
) -> None:
    """Register mesh in MuJoCo specification."""
    spec.add_mesh(
        name=name,
        uservert=vertices.flatten(),
        userface=triangles.flatten(),
        scale=[scale] * 3,
    )


def create_geometry(
    body: mj.MjsBody,
    mesh_name: str,
    geom_type: mj.mjtGeom,
    rgba: List[float],
    density: float,
    friction: List[float],
    solref: List[float],
    solimp: List[float],
    contype: int = 1,
    conaffinity: int = 1,
    group: int = 0,
    euler=[0, 0, 0],
) -> None:
    """Create a geometry in the body."""
    body.add_geom(
        meshname=mesh_name,
        euler=euler,
        type=geom_type,
        rgba=rgba,
        density=density,
        friction=friction,
        solref=solref,
        solimp=solimp,
        contype=contype,
        conaffinity=conaffinity,
        group=group,
    )


def test(scene, body, prefix, euler):
    decimation_pct = 0.01
    scale = 0.001
    visual_rgba: List[float] = (0.9, 0.9, 0.95, 1.0)
    collision_rgba: List[float] = (0.9, 0, 0, 0.3)
    friction: List[float] = (0.1, 0.005, 0.0001)
    solref: List[float] = (0.02, 1)
    solimp: List[float] = (0.9, 0.95, 0.001, 0.5, 2)
    density: float = 1.0
    file_path = "assets/harting/09110007101_100844154MOD000A.obj"
    visual_mesh = load_mesh(file_path)
    collision_mesh = decimate_mesh(visual_mesh, decimation_pct)

    # Extract mesh data
    visual_vertices, visual_triangles = extract_mesh_data(visual_mesh)
    collision_vertices, collision_triangles = extract_mesh_data(collision_mesh)

    name = "contact"

    # Register meshes in MuJoCo spec
    visual_mesh_name = prefix + f"{name}_visual"
    collision_mesh_name = prefix + f"{name}_collision"

    add_mesh_to_spec(scene, visual_mesh_name, visual_vertices, visual_triangles, scale)
    add_mesh_to_spec(
        scene, collision_mesh_name, collision_vertices, collision_triangles, scale
    )

    # Visual geometry (high resolution, no collision)
    create_geometry(
        body=body,
        mesh_name=visual_mesh_name,
        geom_type=mj.mjtGeom.mjGEOM_MESH,
        rgba=visual_rgba,
        density=0,  # Visual only, no mass
        friction=friction,
        solref=solref,
        solimp=solimp,
        contype=0,  # No collision
        conaffinity=0,
        group=2,  # Visual group
        euler=euler,
    )

    # Collision geometry (simplified)
    create_geometry(
        body=body,
        mesh_name=collision_mesh_name,
        geom_type=mj.mjtGeom.mjGEOM_SDF,  # or mjGEOM_MESH
        rgba=collision_rgba,
        density=density,
        friction=friction,
        solref=solref,
        solimp=solimp,
        contype=1,  # Collision enabled
        conaffinity=1,
        group=3,  # Collision group
        euler=euler,
    )


class MjSim(BaseSim):
    def __init__(self):
        super().__init__()

        self._model, self._data = self.init()

        self.threads = [self.spin]

    def init(self):
        # root
        _HERE = Path(__file__).parent.parent
        # scene path
        _XML_SCENE = Path(_HERE / "scenes/empty.xml")

        scene = mj.MjSpec.from_file(str(_XML_SCENE))

        scene.option.solver = mj.mjtSolver.mjSOL_CG
        # scene.option.jacobian = "sparse"
        # scene.option.integrator
        # <option solver="CG" jacobian="sparse" integrator="implicitfast" />

        small_cable_radius = 0.002
        small_cable_twist = 600.0
        small_cable_bend = 100.0
        number_of_small_segments = 10
        small_cable_type = "capsule"

        light = 1.5

        colors = (
            np.array(
                [
                    [
                        light * 71.8,
                        light * 71.8,
                        light * 71.0,
                        255,
                    ],  # Light Grey (RGB: ~211,211,211)
                    [
                        light * 73.7,
                        light * 56.1,
                        light * 0.0,
                        255,
                    ],  # Yellow (RGB: 255,255,0)
                    [
                        light * 82.4,
                        light * 32.2,
                        light * 8.2,
                        255,
                    ],  # Orange (RGB: 255,165,0)
                    [
                        light * 51.0,
                        light * 23.1,
                        light * 14.5,
                        255,
                    ],  # Brown (RGB: ~165,42,42)
                    [
                        light * 0.0,
                        light * 47.8,
                        light * 30.6,
                        255,
                    ],  # Green (RGB: 0,128,0)
                ]
            )
            / 255
        )
        cable = mjs_cable(
            model_name="big_cable",
            curve="0 s 0",
            count="50 1 1",
            geom_type="cylinder",
            geom_size="0.01 0.01",
            bend=10000000.0 / 2,
        )
        small_cable_1 = mjs_cable(
            model_name="small_cable_1",
            curve="0 s 0",
            count=f"{number_of_small_segments} 1 1",
            size="0.05 0.02 0.01",
            geom_type=small_cable_type,
            geom_size=f"{small_cable_radius} {small_cable_radius}",
            euler=f"{np.pi / 2} {np.pi / 2} {np.pi / 2}",
            twist=small_cable_twist,
            bend=small_cable_bend,
            rgba=colors[0],
        )
        small_cable_2 = mjs_cable(
            model_name="small_cable_2",
            curve="0 s 0",
            count=f"{number_of_small_segments} 1 1",
            size="0.05 0.02 0.01",
            geom_type=small_cable_type,
            geom_size=f"{small_cable_radius} {small_cable_radius}",
            euler=f"{np.pi / 2} {np.pi / 2} {np.pi / 2}",
            twist=small_cable_twist,
            bend=small_cable_bend,
            rgba=colors[1],
        )
        small_cable_3 = mjs_cable(
            model_name="small_cable_3",
            curve="0 s 0",
            count=f"{number_of_small_segments} 1 1",
            size="0.05 0.02 0.01",
            geom_type=small_cable_type,
            geom_size=f"{small_cable_radius} {small_cable_radius}",
            euler=f"{np.pi / 2} {np.pi / 2} {np.pi / 2}",
            twist=small_cable_twist,
            bend=small_cable_bend,
            rgba=colors[2],
        )
        small_cable_4 = mjs_cable(
            model_name="small_cable_4",
            curve="0 s 0",
            count=f"{number_of_small_segments} 1 1",
            size="0.05 0.02 0.01",
            geom_type=small_cable_type,
            geom_size=f"{small_cable_radius} {small_cable_radius}",
            euler=f"{np.pi / 2} {np.pi / 2} {np.pi / 2}",
            twist=small_cable_twist,
            bend=small_cable_bend,
            rgba=colors[3],
        )
        small_cable_5 = mjs_cable(
            model_name="small_cable_5",
            curve="0 s 0",
            count=f"{number_of_small_segments} 1 1",
            size="0.05 0.02 0.01",
            geom_type=small_cable_type,
            geom_size=f"{small_cable_radius} {small_cable_radius}",
            euler=f"{np.pi / 2} {np.pi / 2} {np.pi / 2}",
            twist=small_cable_twist,
            bend=small_cable_bend,
            rgba=colors[4],
        )
        b: mj.MjsBody = cable.worldbody.first_body()

        scene.worldbody.add_frame(
            name="cable",
            pos=[0, 0, 0.1],
            euler=np.array([0, 0, 0]),
        ).attach_body(cable.worldbody.first_body(), "cable/").add_freejoint()

        # here we add the end pieces to the small cables

        last_small_cable_1: mj.MjsBody = small_cable_1.body("cable:B_last")

        # add_end_piece(last_small_cable_1)
        last_small_cable_2: mj.MjsBody = small_cable_2.body("cable:B_last")
        # add_end_piece(last_small_cable_2)
        last_small_cable_3: mj.MjsBody = small_cable_3.body("cable:B_last")
        # add_end_piece(last_small_cable_3)
        last_small_cable_4: mj.MjsBody = small_cable_4.body("cable:B_last")
        # add_end_piece(last_small_cable_4)
        last_small_cable_5: mj.MjsBody = small_cable_5.body("cable:B_last")
        # add_end_piece(last_small_cable_5)
        # here we attach the small cables to the big one

        f = b.add_frame(pos=[0.005, 0, 0], euler=[0, 0, np.pi])
        f.attach_body(small_cable_1.worldbody.first_body(), prefix="small_cable_1/")
        test(scene, last_small_cable_1, "small_cable_1/", euler=[0, np.pi / 2, 0])

        f = b.add_frame(pos=[-0.005, 0, 0], euler=[np.pi, 0, 0])
        f.attach_body(small_cable_2.worldbody.first_body(), prefix="small_cable_2")
        test(scene, last_small_cable_2, "small_cable_2/", euler=[0, np.pi / 2, 0])

        f = b.add_frame(pos=[0, 0, 0.005], euler=[np.pi, 0, 0])
        f.attach_body(small_cable_3.worldbody.first_body(), prefix="small_cable_3")
        test(scene, last_small_cable_3, "small_cable_3/", euler=[0, np.pi / 2, 0])

        f = b.add_frame(pos=[0, 0, -0.005], euler=[np.pi, 0, 0])
        f.attach_body(small_cable_4.worldbody.first_body(), prefix="small_cable_4")
        test(scene, last_small_cable_4, "small_cable_4/", euler=[0, np.pi / 2, 0])

        # f = b.add_frame(pos=[0, 0, 0], euler=[np.pi, 0, 0])
        # f.attach_body(small_cable_5.worldbody.first_body(), prefix="small_cable_5")
        # test(scene, last_small_cable_5, "small_cable_5/", euler=[0, np.pi / 2, 0])

        m = scene.compile()
        d = mj.MjData(m)

        # step once to compute the poses of objects
        mj.mj_step(m, d)

        return m, d

    def spin(self, ss: SimSync):
        while True:
            ss.step()
            # input()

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
