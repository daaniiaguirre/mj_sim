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
