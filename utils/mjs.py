# TODO:
# - function to load in mesh
# - function to load in cable
# - function to load in 2D cloth
# - function to load in 3D sponge
# - function to get an empty world
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mujoco as mj
import numpy as np
import open3d as o3d


def empty_world(
    name: str = "empty scene",
    timestep: float = 0.002,
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.82),
    integrator: str = "implicitfast",
    solver: str = "Newton",
    cone_type: str = "elliptic",
    sdf_iterations: int = 5,
    sdf_initpoints: int = 30,
    noslip_iterations: int = 2,
    floor_size: tuple[float, float, float] = (0.0, 0.0, 0.5),
    floor_type: str = "plane",
    enable_touch_sensor: bool = True,
    enable_multiccd: bool = True,
    enable_nativeccd: bool = True,
    skybox_rgb1: tuple[float, float, float] = (0.3, 0.5, 0.7),
    skybox_rgb2: tuple[float, float, float] = (0.0, 0.0, 0.0),
    checker_rgb1: tuple[float, float, float] = (0.2, 0.3, 0.4),
    checker_rgb2: tuple[float, float, float] = (0.1, 0.2, 0.3),
    light_pos: tuple[float, float, float] = (0.0, 0.0, 1.5),
    light_dir: tuple[float, float, float] = (0.0, 0.0, -1.0),
) -> mj.MjSpec:
    """
    Create an empty MuJoCo world with customizable physics and visual properties.

    This function generates a minimal MuJoCo simulation environment with a ground plane,
    basic lighting, and configurable physics parameters. It's useful as a starting point
    for building more complex simulations.

    Args:
        name: Name of the MuJoCo model
        timestep: Simulation timestep in seconds
        gravity: Gravitational acceleration vector (x, y, z) in m/s²
        integrator: Integration method ("implicitfast", "implicit", "Euler", "RK4")
        solver: Constraint solver ("Newton", "PGS", "CG")
        cone_type: Friction cone type ("elliptic", "pyramidal")
        sdf_iterations: Number of SDF iterations for collision detection
        sdf_initpoints: Number of initial points for SDF
        noslip_iterations: Number of no-slip iterations
        floor_size: Size of the floor geometry
        floor_type: Type of floor geometry ("plane", "box", etc.)
        enable_touch_sensor: Whether to enable touch sensor plugin
        enable_multiccd: Whether to enable multi-CCD
        enable_nativeccd: Whether to enable native CCD
        skybox_rgb1: Primary RGB color for skybox gradient
        skybox_rgb2: Secondary RGB color for skybox gradient
        checker_rgb1: Primary RGB color for ground checker pattern
        checker_rgb2: Secondary RGB color for ground checker pattern
        light_pos: Position of the directional light source
        light_dir: Direction of the directional light source

    Returns:
        mj.MjSpec: MuJoCo model specification object

    Examples:
        >>> # Basic empty world
        >>> model = empty_world()

        >>> # Customized world with different gravity and timestep
        >>> model = empty_world(
        ...     name="mars_scene",
        ...     gravity=(0, 0, -3.71),
        ...     timestep=0.001
        ... )

        >>> # World with different visual appearance
        >>> model = empty_world(
        ...     skybox_rgb1=(0.8, 0.6, 0.4),
        ...     skybox_rgb2=(0.2, 0.1, 0.0),
        ...     checker_rgb1=(0.4, 0.3, 0.2),
        ...     checker_rgb2=(0.2, 0.1, 0.1)
        ... )
    """
    # Format gravity vector
    gravity_str = f"{gravity[0]} {gravity[1]} {gravity[2]}"

    # Format floor size
    floor_size_str = f"{floor_size[0]} {floor_size[1]} {floor_size[2]}"

    # Format colors
    skybox_rgb1_str = f"{skybox_rgb1[0]} {skybox_rgb1[1]} {skybox_rgb1[2]}"
    skybox_rgb2_str = f"{skybox_rgb2[0]} {skybox_rgb2[1]} {skybox_rgb2[2]}"
    checker_rgb1_str = f"{checker_rgb1[0]} {checker_rgb1[1]} {checker_rgb1[2]}"
    checker_rgb2_str = f"{checker_rgb2[0]} {checker_rgb2[1]} {checker_rgb2[2]}"

    # Format light properties
    light_pos_str = f"{light_pos[0]} {light_pos[1]} {light_pos[2]}"
    light_dir_str = f"{light_dir[0]} {light_dir[1]} {light_dir[2]}"

    # Build CCD flags
    ccd_flags = []
    if enable_multiccd:
        ccd_flags.append('multiccd="enable"')
    if enable_nativeccd:
        ccd_flags.append('nativeccd="enable"')
    ccd_flags_str = " ".join(ccd_flags)

    # Build extension section conditionally
    extension_section = ""
    if enable_touch_sensor:
        extension_section = """
    <extension>
        <plugin plugin="mujoco.sensor.touch_grid" />
    </extension>"""

    _XML = f"""
<mujoco model="{name}">

    <compiler angle="radian" autolimits="true" />
    <option timestep="{timestep}"
        integrator="{integrator}"
        solver="{solver}"
        gravity="{gravity_str}"
        cone="{cone_type}"
        sdf_iterations="{sdf_iterations}"
        sdf_initpoints="{sdf_initpoints}"
        noslip_iterations="{noslip_iterations}"
    >
        <!-- impratio="100" -->
        <!-- mjMAXCONPAIR="10" -->
        <flag {ccd_flags_str} />
        <!-- <flag nativeccd="enable" /> -->
    </option>
{extension_section}
    <statistic center="0.3 0 0.3" extent="0.8" meansize="0.08" />

    <visual>
        <headlight diffuse="0.6 0.6 0.6" ambient="0.1 0.1 0.1" specular="0 0 0" />
        <rgba haze="0.15 0.25 0.35 1" />
        <global azimuth="120" elevation="-20" offwidth="2000" offheight="2000" />
    </visual>

    <asset>
        <texture type="skybox" builtin="gradient" rgb1="{skybox_rgb1_str}" rgb2="{skybox_rgb2_str}" width="512"
            height="3072" />
        <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="{checker_rgb1_str}"
            rgb2="{checker_rgb2_str}" markrgb="0.8 0.8 0.8" width="300" height="300" />
        <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5"
            reflectance="0.2" />
    </asset>

    <worldbody>
        <light pos="{light_pos_str}" dir="{light_dir_str}" directional="true" />
        <geom name="floor" size="{floor_size_str}" type="{floor_type}" material="groundplane"
            solimp="0.0 0.0 0.0 0.0 1" />
    </worldbody>
</mujoco>
        """
    return mj.MjSpec().from_string(_XML)


def cable(
    name: str = "cable",
    segment_count: int = 10,
    segment_size: Tuple[float, float, float] = (0.915, 0.1, 4.0),
    cable_diameter: float = 0.002,
    mass_per_segment: float = 0.00035,
    twist_stiffness: float = 60000.0,
    bend_stiffness: float = 10000000.0,
    max_velocity: float = 0.0,
    joint_damping: float = 1e-2,
    joint_armature: float = 0.001,
    friction: Tuple[float, float, float] = (0.3, 0.3, 0.3),
    rgba_color: Tuple[float, float, float, float] = (0.2, 0.2, 0.2, 1.0),
    curve: str = "0 s 0",
    initial_config: str = "none",
    condim: int = 4,
    solref: str = "0.00001 1",
    material_type: str = "rubber",
    enable_cable_plugin: bool = True,
) -> mj.MjSpec:
    """
    Create a MuJoCo model of a flexible cable using the cable elasticity plugin.

    This function generates a cable composed of multiple segments that can bend and twist
    with customizable physical properties. The cable uses MuJoCo's composite body type
    and elasticity plugin for realistic deformation behavior.

    Args:
        name: Name of the MuJoCo model
        segment_count: Number of segments in the cable (higher = more resolution)
        segment_size: Size of the cable segments (x, y, z dimensions)
        cable_diameter: Diameter of the cable capsule geometry
        mass_per_segment: Mass of each individual cable segment in kg
        twist_stiffness: Resistance to twisting deformation (in Pa)
        bend_stiffness: Resistance to bending deformation (in Pa)
        max_velocity: Maximum velocity constraint for cable dynamics
        joint_damping: Damping coefficient for cable joints
        joint_armature: Armature (rotational inertia) for cable joints
        friction: Friction coefficients (sliding, torsional, rolling)
        rgba_color: Color of the cable (red, green, blue, alpha)
        curve: Initial curve configuration of the cable
        initial_config: Initial configuration method ("none", "plot", etc.)
        condim: Contact dimensionality (3 for frictionless, 4 for frictional)
        solref: Solver reference parameters for contact
        material_type: Preset material type ("rubber", "copper", "custom")
        enable_cable_plugin: Whether to enable the cable elasticity plugin

    Returns:
        mj.MjSpec: MuJoCo model specification object

    Raises:
        ValueError: If invalid material type is specified

    Examples:
        >>> # Basic rubber cable
        >>> model = cable()

        >>> # Copper cable with different properties
        >>> model = cable(
        ...     material_type="copper",
        ...     segment_count=50,
        ...     cable_diameter=0.001,
        ...     mass_per_segment=0.0001
        ... )

        >>> # Custom material cable
        >>> model = cable(
        ...     material_type="custom",
        ...     twist_stiffness=1e6,
        ...     bend_stiffness=1e7,
        ...     max_velocity=0.5,
        ...     segment_count=20,
        ...     rgba_color=(0.8, 0.1, 0.1, 1.0)  # Red cable
        ... )

        >>> # Heavy industrial cable
        >>> model = cable(
        ...     name="industrial_cable",
        ...     segment_count=30,
        ...     mass_per_segment=0.001,
        ...     cable_diameter=0.005,
        ...     friction=(0.5, 0.5, 0.5),
        ...     bend_stiffness=5e7
        ... )
    """

    # Material presets
    material_presets = {
        "rubber": {"twist": 60000.0, "bend": 10000000.0, "vmax": 0.0},
        "copper": {"twist": 44700000000.0, "bend": 110000000000.0, "vmax": 0.5},
        "soft_rubber": {"twist": 1.51e4, "bend": 3.77e4, "vmax": 0.5},
    }

    # Use preset values if material type is specified
    if material_type in material_presets:
        preset = material_presets[material_type]
        twist_stiffness = preset["twist"]
        bend_stiffness = preset["bend"]
        max_velocity = preset["vmax"]
    elif material_type != "custom":
        raise ValueError(
            f"Unknown material type: {material_type}. "
            f"Available types: {list(material_presets.keys()) + ['custom']}"
        )

    # Format strings for XML
    segment_size_str = f"{segment_size[0]} {segment_size[1]} {segment_size[2]}"
    friction_str = f"{friction[0]} {friction[1]} {friction[2]}"
    rgba_str = f"{rgba_color[0]} {rgba_color[1]} {rgba_color[2]} {rgba_color[3]}"

    # Build cable plugin section conditionally
    plugin_section = ""
    if enable_cable_plugin:
        plugin_section = f"""
                                            <plugin plugin="mujoco.elasticity.cable">
                                                    <config key="twist" value="{twist_stiffness}" />
                                                    <config key="bend" value="{bend_stiffness}" />
                                                    <config key="vmax" value="{max_velocity}" />
                                            </plugin>"""

    # Build extension section conditionally
    extension_section = ""
    if enable_cable_plugin:
        extension_section = """
        <extension>
            <plugin plugin="mujoco.elasticity.cable"/>
        </extension>"""

    _XML = f"""
<mujoco model="{name}">
{extension_section}
    <worldbody>
        <body name="cable">
            <composite prefix="cable:" type="cable" curve="{curve}" count="{segment_count} 1 1" size="{segment_size_str}" initial="{initial_config}">
                {plugin_section}

        <joint kind="main" damping="{joint_damping}" armature="{joint_armature}" />
    <!-- mass = total mass / number of segments -->
            <geom type="capsule"
                    size="{cable_diameter}"
                    rgba="{rgba_str}"
                    mass="{mass_per_segment}"
                    friction="{friction_str}"
                    condim="{condim}"
                    solref="{solref}"
            />
        </composite>
    </body>
</worldbody>
</mujoco>
    """
    return mj.MjSpec().from_string(_XML)


# Convenience functions for common cable types
def rubber_cable(**kwargs) -> mj.MjSpec:
    """Create a rubber cable with preset material properties."""
    return cable(material_type="rubber", **kwargs)


def copper_cable(**kwargs) -> mj.MjSpec:
    """Create a copper cable with preset material properties."""
    return cable(material_type="copper", **kwargs)


def soft_rubber_cable(**kwargs) -> mj.MjSpec:
    """Create a soft rubber cable with preset material properties."""
    return cable(material_type="soft_rubber", **kwargs)


def cloth(
    name: str = "cloth",
    grid_dimensions: Tuple[int, int] = (9, 9),
    grid_spacing: float = 0.05,
    cloth_offset: Tuple[float, float, float] = (0, 0, 1),
    geom_size: float = 0.02,
    geom_type: str = "box",
    mass_per_element: float = 0.0001,
    stretch_stiffness: float = 10000.0,
    bend_stiffness: float = 1000.0,
    shear_stiffness: float = 5000.0,
    damping: float = 0.01,
    friction: Tuple[float, float, float] = (0.3, 0.3, 0.3),
    rgba_color: Tuple[float, float, float, float] = (0.8, 0.8, 0.9, 1.0),
    pinned_coords: Optional[List[Tuple[int, int]]] = None,
    initial_config: str = "none",
    condim: int = 4,
    solref: str = "0.00001 1",
    material_type: str = "cotton",
    enable_grid_plugin: bool = True,
    skin_inflate: float = 0.001,
    skin_subgrid: int = 3,
    skin_texcoord: bool = True,
    prefix: str = "cloth:",
) -> mj.MjSpec:
    """
    Create a MuJoCo model of a flexible cloth using the grid elasticity plugin.

    This function generates a 2D cloth grid that can stretch, bend, and shear
    with customizable physical properties. The cloth uses MuJoCo's composite body type
    and grid elasticity plugin for realistic deformation behavior.

    Args:
        name: Name of the MuJoCo model
        grid_dimensions: Number of grid points in (width, height)
        grid_spacing: Distance between grid points
        cloth_offset: Position offset for the entire cloth (x, y, z)
        geom_size: Size of individual cloth element geometry
        geom_type: Type of geometry for cloth elements ("box", "sphere", "capsule")
        mass_per_element: Mass of each individual cloth element in kg
        stretch_stiffness: Resistance to stretching deformation (in Pa)
        bend_stiffness: Resistance to bending deformation (in Pa)
        shear_stiffness: Resistance to shearing deformation (in Pa)
        damping: Damping coefficient for cloth dynamics
        friction: Friction coefficients (sliding, torsional, rolling)
        rgba_color: Color of the cloth (red, green, blue, alpha)
        pinned_coords: List of (x,y) grid coordinates to pin in place
        initial_config: Initial configuration method ("none", "plot", etc.)
        condim: Contact dimensionality (3 for frictionless, 4 for frictional)
        solref: Solver reference parameters for contact
        material_type: Preset material type ("cotton", "silk", "rubber", "custom")
        enable_grid_plugin: Whether to enable the grid elasticity plugin
        skin_inflate: Skin inflation thickness for rendering
        skin_subgrid: Subgrid resolution for smoother rendering
        skin_texcoord: Whether to enable texture coordinates
        prefix: Naming prefix for cloth elements

    Returns:
        mj.MjSpec: MuJoCo model specification object

    Raises:
        ValueError: If invalid material type is specified

    Examples:
        >>> # Basic cotton cloth
        >>> model = cloth()

        >>> # Silk cloth with different properties
        >>> model = cloth(
        ...     material_type="silk",
        ...     grid_dimensions=(15, 15),
        ...     grid_spacing=0.03,
        ...     mass_per_element=0.00005
        ... )

        >>> # Custom material cloth
        >>> model = cloth(
        ...     material_type="custom",
        ...     stretch_stiffness=50000.0,
        ...     bend_stiffness=5000.0,
        ...     shear_stiffness=25000.0,
        ...     grid_dimensions=(12, 12),
        ...     rgba_color=(0.9, 0.1, 0.1, 1.0)  # Red cloth
        ... )

        >>> # Heavy rubber sheet
        >>> model = cloth(
        ...     name="rubber_sheet",
        ...     material_type="rubber",
        ...     grid_dimensions=(20, 20),
        ...     mass_per_element=0.0005,
        ...     friction=(0.8, 0.8, 0.8),
        ...     pinned_coords=[(0, 0), (19, 0), (0, 19), (19, 19)]
        ... )

        >>> # Cloth with specific pinned corners
        >>> model = cloth(
        ...     pinned_coords=[(0, 0), (8, 0)],  # Pin top corners
        ...     grid_dimensions=(10, 10),
        ...     grid_spacing=0.04
        ... )
    """

    # Material presets
    material_presets = {
        "cotton": {
            "stretch": 10000.0,
            "bend": 1000.0,
            "shear": 5000.0,
        },
        "silk": {
            "stretch": 5000.0,
            "bend": 500.0,
            "shear": 2000.0,
        },
        "rubber": {
            "stretch": 50000.0,
            "bend": 5000.0,
            "shear": 25000.0,
        },
        "leather": {
            "stretch": 80000.0,
            "bend": 10000.0,
            "shear": 40000.0,
        },
    }

    # Use preset values if material type is specified
    if material_type in material_presets:
        preset = material_presets[material_type]
        stretch_stiffness = preset["stretch"]
        bend_stiffness = preset["bend"]
        shear_stiffness = preset["shear"]
    elif material_type != "custom":
        raise ValueError(
            f"Unknown material type: {material_type}. "
            f"Available types: {list(material_presets.keys()) + ['custom']}"
        )

    # Format strings for XML
    grid_count_str = f"{grid_dimensions[0]} {grid_dimensions[1]} 1"
    offset_str = f"{cloth_offset[0]} {cloth_offset[1]} {cloth_offset[2]}"
    friction_str = f"{friction[0]} {friction[1]} {friction[2]}"
    rgba_str = f"{rgba_color[0]} {rgba_color[1]} {rgba_color[2]} {rgba_color[3]}"

    # Build pinned coordinates
    pin_section = ""
    if pinned_coords:
        for coord in pinned_coords:
            pin_section += f'\n                <pin coord="{coord[0]} {coord[1]}" />'

    # Build grid plugin section conditionally
    plugin_section = ""
    if enable_grid_plugin:
        plugin_section = f"""
                <plugin plugin="mujoco.elasticity.grid">
                    <config key="stretch" value="{stretch_stiffness}" />
                    <config key="bend" value="{bend_stiffness}" />
                    <config key="shear" value="{shear_stiffness}" />
                </plugin>"""

    # Build extension section conditionally
    extension_section = ""
    # if enable_grid_plugin:
    #     extension_section = """
    #     <extension>
    #         <plugin plugin="mujoco.elasticity.grid"/>
    #     </extension>"""

    # Build skin section
    skin_section = ""
    # if enable_grid_plugin:
    #     skin_section = f"""
    #             <skin material="cloth_material" inflate="{skin_inflate}" subgrid="{skin_subgrid}" texcoord="{"true" if skin_texcoord else "false"}" />"""

    _XML = f"""
<mujoco model="{name}">
{extension_section}

    <asset>
        <material name="cloth_material" rgba="{rgba_str}" specular="0.5" shininess="0.5" />
    </asset>

    <worldbody>
        <body name="cloth">
            <composite name="{name} type="grid" count="{grid_count_str}" spacing="{grid_spacing}"  >
                {plugin_section}
                {pin_section}

                {skin_section}
            </composite>
        </body>
    </worldbody>
</mujoco>
    """

    return mj.MjSpec().from_string(_XML)


# Convenience functions for common cloth types
def cotton_cloth(**kwargs) -> mj.MjSpec:
    """Create a cotton cloth with preset material properties."""
    return cloth(material_type="cotton", **kwargs)


def silk_cloth(**kwargs) -> mj.MjSpec:
    """Create a silk cloth with preset material properties."""
    return cloth(material_type="silk", **kwargs)


def rubber_sheet(**kwargs) -> mj.MjSpec:
    """Create a rubber sheet with preset material properties."""
    return cloth(material_type="rubber", **kwargs)


def leather_cloth(**kwargs) -> mj.MjSpec:
    """Create a leather cloth with preset material properties."""
    return cloth(material_type="leather", **kwargs)


def mesh(
    name: str,
    file_path: Union[str, Path],
    pos: List[float] = (0, 0, 0),
    euler: List[float] = (0, 0, 0),
    scale: float = 1.0,
    density: float = 1000.0,
    decimation_pct: float = 0.05,
    visual_rgba: List[float] = (0.9, 0.9, 0.95, 1.0),
    collision_rgba: List[float] = (0.9, 0, 0, 0.3),
    add_freejoint: bool = False,
    friction: List[float] = (0.1, 0.005, 0.0001),
    solref: List[float] = (0.02, 1),
    solimp: List[float] = (0.9, 0.95, 0.001, 0.5, 2),
) -> mj.MjSpec:
    """
    Add a mesh object to MuJoCo scene with separate visual and collision geometries.

    Args:
        name: Unique name for the mesh object
        file_path: Path to the mesh file (.obj, .stl, etc.)
        pos: Position [x, y, z] of the mesh body
        euler: Euler angles [roll, pitch, yaw] for orientation
        scale: Uniform scale factor for the mesh
        density: Density of the object (kg/m³)
        decimation_pct: Percentage of triangles to keep for collision mesh (0.0-1.0)
        visual_rgba: Color and transparency for visual geometry [r, g, b, a]
        collision_rgba: Color and transparency for collision geometry [r, g, b, a]
        add_freejoint: Whether to add a free joint to the body
        friction: Contact friction parameters [sliding, torsional, rolling]
        solref: Solver reference parameters
        solimp: Solver impedance parameters

    Returns:
        The created body containing visual and collision geometries
    """

    spec = mj.MjSpec()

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
    ) -> None:
        """Create a geometry in the body."""
        body.add_geom(
            meshname=mesh_name,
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

    # Load and process meshes
    visual_mesh = load_mesh(file_path)
    collision_mesh = decimate_mesh(visual_mesh, decimation_pct)

    # Extract mesh data
    visual_vertices, visual_triangles = extract_mesh_data(visual_mesh)
    collision_vertices, collision_triangles = extract_mesh_data(collision_mesh)

    # Register meshes in MuJoCo spec
    visual_mesh_name = f"{name}_visual"
    collision_mesh_name = f"{name}_collision"

    add_mesh_to_spec(spec, visual_mesh_name, visual_vertices, visual_triangles, scale)
    add_mesh_to_spec(
        spec, collision_mesh_name, collision_vertices, collision_triangles, scale
    )

    # Create body and geometries
    body = spec.worldbody.add_body(name=name, pos=pos, euler=euler)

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
    )

    # Add free joint if requested
    if add_freejoint:
        body.add_freejoint()

    print(f"Created mesh object '{name}' with visual and collision geometries")
    return spec
