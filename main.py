import argparse

# from test_sim import MjSim
from sim import MjSim


def main():
    parser = argparse.ArgumentParser(
        description="MuJoCo simulation of manipulators and controllers."
    )
    # parser.add_argument(
    #     "--scene_path", type=str, default="assets/gelsight_mini/scene.xml"
    # )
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

    args, _ = parser.parse_known_args()

    print(" > Loaded configs:")
    for key, value in vars(args).items():
        print(f"\t{key:30}{value}")

    sim = MjSim(args)
    # sim = MjSim(args)
    sim.run()


if __name__ == "__main__":
    main()
