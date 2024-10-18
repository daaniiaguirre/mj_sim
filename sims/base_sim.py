import queue
import time
import warnings
from abc import ABC, abstractmethod

import mujoco as mj


class BaseSim(ABC):
    """
    Abstract base class for MuJoCo robot simulations.

    This class serves as the foundational framework for simulating robots in MuJoCo. It defines
    key properties and methods that must be implemented in subclasses, including access to
    the simulation's dynamic data (`MjData`), the static model (`MjModel`), and control mechanisms.

    Child classes are responsible for implementing the control logic (`control_loop`) and handling
    user inputs via the keyboard (`keyboard_callback`). The `run` method provides a basic structure
    for running the main simulation loop, handling viewer synchronization, and processing user inputs
    in real-time.

    This base class includes functionality to issue warnings if important methods, such as the control
    loop or keyboard callback, are not implemented in a subclass.
    """

    def __init__(self) -> None:
        self._control_loop_warning_issued = False
        self._keyboard_callback_warning_issued = False

    @property
    @abstractmethod
    def data(self) -> mj.MjData:
        """
        Access the current simulation data.

        This property provides access to an instance of the `MjData` class, which contains the dynamic
        simulation state. This includes quantities such as joint positions, velocities,
        actuator forces, and sensory information. The `MjData` object is updated at each simulation step
        and can be used to inspect the real-time state of said simulation.

        Returns
        -------
        mj.MjData
            An object representing the current dynamic state of the simulation.
        """
        raise NotImplementedError("property 'data' must be implemented in simulation.")

    @property
    @abstractmethod
    def model(self) -> mj.MjModel:
        """
        Access the model of the MuJoCo simulation.

        This property returns an instance of the `MjModel` class, which describes the physical and
        mechanical properties of the simulation. The `MjModel` object contains static information about the
        simulation such as its kinematic trees, inertial properties, joint and actuator definitions, and geometry
        configurations. It is used to define the system's structure and behavior within the simulation.

        Returns
        -------
        mj.MjModel
            An object representing the static model of the system and overall MuJoCo simulation.
        """
        raise NotImplementedError("property 'model' must be implemented in robot.")

    def control_loop(self) -> None:
        """
        Main control loop for the robot simulation.

        This method is intended to be overridden in the child class to implement the robot's control
        logic. The control loop is typically responsible for computing control signals based on the
        current state of the simulation (e.g., sensor data) and applying these signals to the robot's
        actuators. The frequency of the control loop matches the simulation step rate.

        If this method is not implemented in the child class, a warning will be issued.

        Raises
        ------
        UserWarning
            If the method is not implemented in the child class.
        """
        if not self._control_loop_warning_issued:
            warnings.warn(
                "Method 'control_loop' is not implemented in the sim child class.",
                UserWarning,
            )
            self._control_loop_warning_issued = True
        return

    def keyboard_callback(self, key: int) -> None:
        """
        Handle keyboard inputs during the simulation.

        This method is intended to be overridden in the child class to define how the simulation responds
        to specific keyboard inputs. The `key` parameter corresponds to the key pressed by the user,
        allowing for custom behavior (e.g., sending trajectories to robots' task queues, logging data
        or start/stopping processes).

        If this method is not implemented in the child class, a warning will be issued.

        Parameters
        ----------
        key : int
            The key pressed by the user represented by a key code.

        Raises
        ------
        UserWarning
            If the method is not implemented in the child class.
        """
        if not self._keyboard_callback_warning_issued:
            warnings.warn(
                "Method 'keyboard_callback' is not implemented in the sim child class.",
                UserWarning,
            )
            self._keyboard_callback_warning_issued = True
        return

    def run(self, headless: bool = False) -> None:
        """
        Run the main simulation loop with or without the MuJoCo viewer.

        This method starts the simulation loop, either with the MuJoCo viewer or in headless mode,
        depending on the `headless` argument. In non-headless mode, the viewer is launched to manage
        keyboard events, synchronize with the simulation, and control the timing of each simulation step.
        The camera view is rendered if enabled. In headless mode, the simulation runs in the background
        without any visual output, stepping through each simulation step while performing the control loop.

        Parameters
        ----------
        headless : bool, optional
            If True, the simulation runs without rendering or a viewer (default is False).

        Returns
        -------
        None
        """

        if headless:
            print("Running MuJoCo Headless...")
            while True:
                mj.mj_step(self.model, self.data)
                self.control_loop()

        # in order to enable camera rendering in main thread, queue the key events
        key_queue = queue.Queue()

        with mj.viewer.launch_passive(
            model=self.model,
            data=self.data,
            key_callback=lambda key: key_queue.put(key),
        ) as viewer:
            while viewer.is_running():
                step_start = time.time()

                while not key_queue.empty():
                    self.keyboard_callback(key_queue.get())

                # step simulation one time step
                mj.mj_step(self._model, self._data)

                # call control loop -> step -> robot -> task queue
                self.control_loop()

                viewer.sync()

                time_until_next_step = self.model.opt.timestep - (
                    time.time() - step_start
                )
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
