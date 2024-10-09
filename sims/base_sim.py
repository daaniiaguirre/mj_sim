# from sensors import Camera


# class BaseSim:
#     def __init__(self) -> None:
#         pass

#     @abstractmethod
#     def control_loop() -> None:
#         raise NotImplementedError("Method 'step' must be implemented in controller.")

#     def render_all_cams(self):
#         for k, v in self.__dict__.items():
#             if isinstance(v, Camera):  # Check if it's an instance of C or its subclass
#                 v._renderer.render()

#     @abstractmethod
#     def run(self) -> None:
#         """
#         Run the main simulation loop with the MuJoCo viewer.

#         This method starts the MuJoCo viewer, manages keyboard events, synchronizes the viewer
#         with the simulation, and controls the timing of each simulation step. It also renders
#         the camera view if the camera is enabled.

#         Returns
#         ----------
#         None
#         """

#         if self._args.headless:
#             print("Running MuJoCo Headless...")
#             while True:
#                 mj.mj_step(self._model, self._data)
#                 self.control_loop()

#         # in order to enable camera rendering in main thread, queue the key events
#         key_queue = queue.Queue()

#         with mj.viewer.launch_passive(
#             model=self._model,
#             data=self._data,
#             key_callback=lambda key: key_queue.put(key),
#         ) as viewer:
#             if hasattr(self, "cam"):
#                 self.cam._renderer.render()

#             # toggle site frame visualization.
#             if self._args.show_site_frames:
#                 viewer.opt.frame = mj.mjtFrame.mjFRAME_SITE

#             while viewer.is_running():
#                 step_start = time.time()

#                 while not key_queue.empty():
#                     self.keyboard_callback(key_queue.get())

#                 # step simulation one time step
#                 mj.mj_step(self._model, self._data)

#                 # call control loop
#                 self.control_loop()

#                 viewer.sync()

#                 time_until_next_step = self.dt - (time.time() - step_start)
#                 if time_until_next_step > 0:
#                     time.sleep(time_until_next_step)
