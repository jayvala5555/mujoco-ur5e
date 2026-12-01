import argparse
from pathlib import Path

import mujoco
import numpy as np

from lerobot.datasets import LeRobotDataset

from src.simulation.environment import Workcell
from src.control.expert_controller import ExpertController


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPO_ID = "local/ur5e_pick_place"

TASK = "Pick up the red cube and place it in the blue tray."

FPS = 20
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# TRAY_POSITION = (0.65, 0.12)

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
    "left_finger_joint",
    "right_finger_joint",
]

# Five cube positions
CUBE_POSITIONS = [
    (0.35, 0.22),
    (0.35, -0.20),
    (0.45, 0.00),
    (0.45, 0.22),
    (0.55, -0.20),
]

POSITION_JITTER = 0.005  # 5 mm in positions for dataset variation

# Five tray center positions, around the already-tested location
TRAY_POSITIONS = [
    (0.61, 0.10),
    (0.63, 0.15),
    (0.65, 0.12),
    (0.67, 0.09),
    (0.69, 0.14),
]


class EpisodeRecorder:
    def __init__(self, env, dataset):
        self.env = env
        self.dataset = dataset

        self.renderer = mujoco.Renderer(
            env.model,
            height=IMAGE_HEIGHT,
            width=IMAGE_WIDTH,
        )

        self.joint_qpos_addresses = []

        for name in JOINT_NAMES:
            joint_id = mujoco.mj_name2id(
                env.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            if joint_id < 0:
                raise ValueError(f"Joint not found: {name}")

            self.joint_qpos_addresses.append(
                env.model.jnt_qposadr[joint_id]
            )

        self.frame_count = 0

    def capture(self):
        # Render the workcell camera.
        self.renderer.update_scene(
            self.env.data,
            camera="workcell_camera",
        )

        image = self.renderer.render()

        # Current robot and gripper positions.
        state = np.array(
            [
                self.env.data.qpos[address]
                for address in self.joint_qpos_addresses
            ],
            dtype=np.float32,
        )

        # Expert controller's eight actuator targets.
        action = self.env.data.ctrl[:8].copy()

        # Respect actuator control limits.
        for i in range(8):
            if self.env.model.actuator_ctrllimited[i]:
                lower, upper = self.env.model.actuator_ctrlrange[i]
                action[i] = np.clip(action[i], lower, upper)

        action = action.astype(np.float32)

        frame = {
            "observation.images.top": np.ascontiguousarray(image),
            "observation.state": state,
            "action": action,
            "task": TASK,
        }

        self.dataset.add_frame(frame)
        self.frame_count += 1

    def close(self):
        self.renderer.close()


def create_features():
    return {
        "observation.images.top": {
            "dtype": "video",
            "shape": (
                IMAGE_HEIGHT,
                IMAGE_WIDTH,
                3,
            ),
            "names": [
                "height",
                "width",
                "channel",
            ],
        },

        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": JOINT_NAMES,
        },

        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": JOINT_NAMES,
        },
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/lerobot/ur5e_pick_place_v1",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    output_path = PROJECT_ROOT / args.output

    if output_path.exists():
        raise FileExistsError(
            f"Dataset directory already exists: {output_path}\n"
            "Choose another --output path."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Initialize simulation and controller.
    env = Workcell()

    controller = ExpertController(env)

    # 25 physics steps = 20 Hz.
    sample_interval = round(
        (1.0 / FPS) / env.model.opt.timestep
    )

    if not np.isclose(
        sample_interval * env.model.opt.timestep,
        1.0 / FPS,
    ):
        raise ValueError("Sampling frequency does not align with simulation timestep.")

    env.sample_every_n_steps = sample_interval

    # Initialize camera renderer.
    # Renderer is created before dataset creation so that a camera
    # initialization failure does not leave an empty dataset behind.
    dataset = None
    recorder = None

    rng = np.random.default_rng(args.seed)

    # position_indices = np.tile(
    #     np.arange(len(CUBE_POSITIONS)),
    #     int(np.ceil(args.episodes / len(CUBE_POSITIONS))),
    # )

    # rng.shuffle(position_indices)
    # position_indices = position_indices[:args.episodes]

    # Every cube-tray combination appears twice for 50 episodes.
    position_idx_pairs = [
        (cube_index, tray_index)
        for cube_index in range(len(CUBE_POSITIONS))
        for tray_index in range(len(TRAY_POSITIONS))
    ]

    position_idx_pairs = position_idx_pairs * 2
    rng.shuffle(position_idx_pairs)

    if args.episodes > len(position_idx_pairs):
        raise ValueError(
            f"Maximum balanced dataset size is {len(position_idx_pairs)} episodes."
        )

    position_idx_pairs = position_idx_pairs[:args.episodes]

    try:
        # Create official LeRobot dataset.
        dataset = LeRobotDataset.create(
            repo_id=REPO_ID,
            root=output_path,
            fps=FPS,
            robot_type="ur5e",
            features=create_features(),
            use_videos=True,
            image_writer_processes=0,
            image_writer_threads=0,
            batch_encoding_size=1,
            streaming_encoding=False,
            encoder_threads=1,
        )

        recorder = EpisodeRecorder(env, dataset)

        env.sample_callback = recorder.capture

        successful_episodes = 0
        failed_episodes = 0

        print("\n======================================")
        print("UR5e LeRobot Dataset Generation")
        print("======================================")
        print("Episodes requested:", args.episodes)
        print("FPS:", FPS)
        print("Camera:", f"{IMAGE_WIDTH}x{IMAGE_HEIGHT}")
        print("Output:", output_path)

        for episode_index, (cube_position_index, tray_position_index) in enumerate(position_idx_pairs):
            cube_base = np.array(CUBE_POSITIONS[cube_position_index])
            tray_base = np.array(TRAY_POSITIONS[tray_position_index])
            
            # Small random offsets for trajectory diversity.
            cube_xy = tuple(
                cube_base + rng.uniform(
                    -POSITION_JITTER,
                    POSITION_JITTER,
                    size=2,
                )
            )

            tray_xy = tuple(
                tray_base + rng.uniform(
                    -POSITION_JITTER,
                    POSITION_JITTER,
                    size=2,
                )
            )

            print(f"\nEpisode {episode_index + 1}/{args.episodes}")
            print("Cube position:", np.round(cube_xy, 4))
            print("Tray position:", np.round(tray_xy, 4))

            result = controller.run_pick_place(
                cube_xy=cube_xy,
                tray_xy=tray_xy,
            )

            if result["success"]:
                dataset.save_episode(
                    parallel_encoding=False
                )

                successful_episodes += 1

                print(
                    "Episode saved:",
                    recorder.frame_count,
                    "frames",
                )

            else:
                dataset.clear_episode_buffer()

                failed_episodes += 1

                print("Episode rejected:", result.get("error"))

            recorder.frame_count = 0

        print("\n======================================")
        print("Recording Summary")
        print("======================================")
        print("Successful:", successful_episodes)
        print("Failed:", failed_episodes)

    finally:
        env.sample_callback = None

        if dataset is not None:
            if dataset.has_pending_frames():
                dataset.clear_episode_buffer()

            dataset.finalize()

        if recorder is not None:
            recorder.close()

    # Verify that the saved dataset can be loaded.
    if successful_episodes > 0:
        print("\nVerifying saved LeRobot dataset...")

        loaded_dataset = LeRobotDataset(
            repo_id=REPO_ID,
            root=output_path,
        )

        print("Total frames:", len(loaded_dataset))
        print("Total episodes:", loaded_dataset.num_episodes)

        sample = loaded_dataset[0]

        print(
            "Image shape:",
            tuple(sample["observation.images.top"].shape),
        )

        print(
            "State shape:",
            tuple(sample["observation.state"].shape),
        )

        print(
            "Action shape:",
            tuple(sample["action"].shape),
        )

        print(f"\nDataset {args.output} verification completed.")

    else:
        print("\nNo successful episodes were recorded.")


if __name__ == "__main__":
    main()