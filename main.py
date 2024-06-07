import sys
import argparse
import logging

from sim import MjSim

_logger = logging.getLogger('mj_sim')

def setup_logging(loglevel):
    """Setup basic logging

    Args:
      loglevel (int): minimum loglevel for emitting messages
    """
    logformat = "[%(asctime)s] %(levelname)s: %(message)s"
    logging.basicConfig(level=loglevel, stream=sys.stdout,
                        format=logformat, datefmt="%Y-%m-%d %H:%M:%S")


def main():
    parser = argparse.ArgumentParser(
        description="MuJoCo simulation of manipulators and controllers."
    )

    parser.add_argument("--scene_path", type=str, default="scenes/scene.xml")
    parser.add_argument(
        "--show_site_frames",
        type=lambda x: (str(x).lower() in ["true", "1", "yes"]),
        default=True,
    )
    parser.add_argument(
        "--gravity_comp",
        type=lambda x: (str(x).lower() in ["true", "1", "yes"]),
        default=True,
    )
    parser.add_argument(
        "--manual_ctrl",
        type=lambda x: (str(x).lower() in ["true", "1", "yes"]),
        default=False,
    )
    parser.add_argument("--render_size", type=float, default=0.1, help="test")
    parser.add_argument("--state0", type=str, default="home", help="test")

    parser.add_argument("--cam_width", type=int, default=640, help="test")
    parser.add_argument("--cam_height", type=int, default=480, help="test")
    parser.add_argument(
        "-v",
        "--verbose",
        dest="loglevel",
        help="set loglevel to INFO",
        action="store_const",
        const=logging.INFO)

    args, _ = parser.parse_known_args()

    # set the default log level to INFO
    _logger.setLevel(logging.INFO)
    setup_logging(args.loglevel)

    _logger.info(" > Loaded configuration:")
    for key, value in vars(args).items():
        _logger.info(f"\t{key:30}{value}")

    sim = MjSim(args)
    sim.run()


if __name__ == "__main__":
    main()

