import mujoco
import mujoco as mj
import numpy as np
import spatialmath as sm


def frame(scene: mj.MjvScene, T: sm.SE3, scale: float = 0.1, name: str = None) -> None:
    # def add_arrow(scene, from_, to, radius=0.03, rgba=[0.2, 0.2, 0.6, 1]):
    """Add an arrow to the scene."""
    red = np.array([1, 0, 0, 1])
    green = np.array([0, 1, 0, 1])
    blue = np.array([0, 0, 1, 1])

    for i, color in enumerate([red, green, blue]):
        scene.geoms[scene.ngeom].category = mj.mjtCatBit.mjCAT_STATIC
        mj.mjv_initGeom(
            geom=scene.geoms[scene.ngeom],
            type=mj.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.zeros(9),
            rgba=np.asarray(color).astype(np.float32),
        )
        mj.mjv_connector(
            geom=scene.geoms[scene.ngeom],
            type=mj.mjtGeom.mjGEOM_ARROW,
            width=scale / 20,
            from_=T.t,
            to=T.t + T.R[:, i] * scale,
        )
        scene.ngeom += 1

    if name is not None:
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            type=mujoco.mjtGeom.mjGEOM_LABEL,
            size=np.array([0.2, 0.2, 0.2]),  # label_size
            pos=T.t
            + np.array(
                [0.01, 0.01, 0.01]
            ),  # lebel position, here is 1 meter above the root joint
            mat=T.R.flatten(),  # label orientation, here is no rotation
            rgba=np.array([0.1, 0.1, 0.1, 1]),  # invisible
        )
        geom.label = name  # receive string input only
        scene.ngeom += 1


def world_frame(scene: mj.MjvScene) -> None:
    red = np.array([1, 0, 0, 1])
    green = np.array([0, 1, 0, 1])
    blue = np.array([0, 0, 1, 1])

    for i, color in enumerate([red, green, blue]):
        scene.geoms[scene.ngeom].category = mj.mjtCatBit.mjCAT_STATIC
        mj.mjv_initGeom(
            geom=scene.geoms[scene.ngeom],
            type=mj.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=np.zeros(9),
            rgba=np.asarray(color).astype(np.float32),
        )
        mj.mjv_connector(
            geom=scene.geoms[scene.ngeom],
            type=mj.mjtGeom.mjGEOM_ARROW,
            width=0.01,
            from_=np.array([0, 0, 0]),
            to=np.array(color[:3]),
        )
        scene.ngeom += 1


def mjs_cable(
    model_name: str = "cable",
    prefix: str = "cable:",
    curve: str = "0 s 0",
    count: str = "10 1 1",
    twist: float = 60000.0,
    bend: float = 10000000.0,
    vmax: float = 0,
    size: str = 1,
    segment_size: float = 0.002,
    mass: float = 0.00035,
    rgba: list = "0.2 0.2 0.2 1",
) -> mj.MjSpec:
    _XML = f"""
<mujoco model="{model_name}">
    <extension>
        <plugin plugin="mujoco.elasticity.cable"/>
    </extension>

    <worldbody>
    
        <body name="{model_name}">
            <composite prefix="{prefix}" type="cable" curve="{curve}" count="{count}" size="{size}" initial="none">
                <plugin plugin="mujoco.elasticity.cable">
                    <config key="twist" value="{twist}" />
                    <config key="bend" value="{bend}" />
                    <config key="vmax" value="{vmax}" />
                </plugin>
                <joint kind="main" damping="1e-2" armature="0.001" />
                <geom type="capsule"
                    size="{segment_size}"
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
