import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from lerobot.datasets import LeRobotDataset


ROOT = Path(__file__).resolve().parents[1]

# DATASET_PATH = ROOT / "data/lerobot/ur5e_pick_place_smoke"
REPO_ID = "local/ur5e_pick_place"

PREVIEW_DIR = ROOT / "outputs/dataset_preview"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        default="data/lerobot/ur5e_pick_place_smoke",
    )

    args = parser.parse_args()

    dataset_path = ROOT / args.dataset

    print("\n========== DATASET INSPECTION ==========")

    dataset = LeRobotDataset(
        repo_id=REPO_ID,
        root=dataset_path,
    )

    print("Dataset path:", dataset_path)
    print("Total frames:", len(dataset))
    print("Total episodes:", dataset.num_episodes)

    # -------------------------------------------------
    # 1. Dataset information
    # -------------------------------------------------

    info_path = dataset_path / "meta/info.json"

    if info_path.exists():
        import json

        with open(info_path) as file:
            info = json.load(file)

        print("\n========== DATASET INFO ==========")
        print(json.dumps(info, indent=2))

    # -------------------------------------------------
    # 2. Language task annotations
    # -------------------------------------------------

    tasks_path = dataset_path / "meta/tasks.parquet"

    print("\n========== TASK ANNOTATIONS ==========")

    if tasks_path.exists():
        tasks = pd.read_parquet(tasks_path)
        print(tasks.to_string())
    else:
        print("tasks.parquet not found")

    # -------------------------------------------------
    # 3. Episode metadata
    # -------------------------------------------------

    print("\n========== EPISODE METADATA ==========")

    episode_files = sorted(
        (dataset_path / "meta/episodes").rglob("*.parquet")
    )

    for path in episode_files:
        episodes = pd.read_parquet(path)
        print("\nFile:", path.name)
        print(episodes.to_string(index=False))

    # -------------------------------------------------
    # 4. Raw frame data
    # -------------------------------------------------

    print("\n========== FRAME DATA ==========")

    data_files = sorted(
        (dataset_path / "data").rglob("*.parquet")
    )

    for path in data_files:
        frame_data = pd.read_parquet(path)

        print("\nFile:", path.name)
        print("Columns:", frame_data.columns.tolist())
        print(frame_data.head(5).to_string(index=False))

    # -------------------------------------------------
    # 5. Load and visualize actual samples
    # -------------------------------------------------

    print("\n========== SAMPLE INSPECTION ==========")

    # remove all images first before adding sample's images
    for item in PREVIEW_DIR.rglob("*"):
        if item.is_file():
            item.unlink()

    indices = sorted(set([
        0,
        len(dataset) // 4,
        len(dataset) // 2,
        (3 * len(dataset)) // 4,
        len(dataset) - 1,
    ]))

    for index in indices:
        sample = dataset[index]

        print(f"\nSample index: {index}")
        print("Available keys:", list(sample.keys()))

        state = sample["observation.state"]
        action = sample["action"]

        state = state.detach().cpu().numpy()
        action = action.detach().cpu().numpy()

        print("State:", np.round(state, 4))
        print("Action:", np.round(action, 4))

        # Image is returned as C x H x W.
        image = sample["observation.images.top"].cpu().numpy()

        # CHW -> HWC
        image = np.transpose(image, (1, 2, 0))

        # Normalized float [0, 1] -> uint8 [0, 255]
        if image.max() <= 1.0:
            image = image * 255.0

        image = np.clip(image, 0, 255).astype(np.uint8)

        # RGB -> BGR for OpenCV
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        image_path = PREVIEW_DIR / f"frame_{index:04d}.png"

        cv2.imwrite(str(image_path), image)

        print("Saved image:", image_path)

        # Print task if the API exposes it in the sample.
        if "task" in sample:
            print("Task:", sample["task"])

        if "task_index" in sample:
            print("Task index:", sample["task_index"])

    print("\n========== INSPECTION COMPLETE ==========")
    print("Preview images:", PREVIEW_DIR)


if __name__ == "__main__":
    main()