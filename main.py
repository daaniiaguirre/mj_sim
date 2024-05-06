import argparse
from sim import MjSim

def main():
    
    parser = argparse.ArgumentParser(description='MuJoCo simulation of manipulators and controllers.')
    # parser.add_argument('--scene_path',                type=str,                                               default="kuka_iiwa_14/scene.xml")
    parser.add_argument('--scene_path',                type=str,                                               default="universal_robots_ur5e/scene.xml")
    parser.add_argument('--show_attachment_site_frame',type=lambda x: (str(x).lower() in ['true','1', 'yes']), default=True)
    parser.add_argument('--gravity_comp',              type=lambda x: (str(x).lower() in ['true','1', 'yes']), default=True)
    parser.add_argument('--manual',                    type=lambda x: (str(x).lower() in ['true','1', 'yes']), default=False)

    args, _ = parser.parse_known_args()

    print(" > Loaded configs:")
    for key, value in vars(args).items():
        print(f'\t{key:30}{value}')

    sim = MjSim(args)
    sim.run()

if __name__ == "__main__":
    main()  