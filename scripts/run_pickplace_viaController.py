import argparse

import mujoco.viewer

from src.simulation.environment import Workcell
from src.control.expert_controller import ExpertController


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening the MuJoCo viewer",
    )
    args = parser.parse_args()

    env = Workcell()
    controller = ExpertController(env)

    if args.headless:
        result = controller.run_pick_place()
        print("\nFinal result:", result)
        return

    with mujoco.viewer.launch_passive(
        env.model, env.data
    ) as viewer:

        # Set your custom camera angle immediately after opening
        with viewer.lock():
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_WORLD
            
            viewer.cam.azimuth = 179.41
            viewer.cam.elevation = -23.65
            viewer.cam.distance = 1.36
            viewer.cam.lookat[:] = [0.3941, 0.0242, 0.6667] # Adjust [x, y, z] to center on your table/robot

        env.set_viewer(viewer)

        print("Viewer ready. Press Ctrl+C to stop.")
        
        # cube position variations cube_xy = {(0.55, -0.2), (0.35, 0.22), (0.80, 0.28)}
        result = controller.run_pick_place()

        print("\nFinal result:", result)

        while viewer.is_running():
            viewer.sync()


if __name__ == "__main__":
    main()
