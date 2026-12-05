
from pathlib import Path
import time

import torch
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models/smolvla_ur5e_v1/ur5e_smolvla_v1/checkpoints/005000/pretrained_model"
DATASET_PATH = ROOT / "data/lerobot/ur5e_pick_place_v1"

TASK = "Pick up the red cube and place it in the blue tray."
DEVICE = "cpu"
CHUNK_SIZE = 50

NAMES = [
    "joint1", "joint2", "joint3", "joint4",
    "joint5", "joint6", "left_finger", "right_finger"
]


def main():
    print("\n========== SMOLVLA ACTION EVALUATION ==========")

    dataset = LeRobotDataset(
        repo_id="ur5e_pick_place_v1",
        root=DATASET_PATH,
    )

    print("\nLoading first 50 expert actions...")
    ground_truth = torch.stack([
        dataset[i]["action"].float()
        for i in range(CHUNK_SIZE)
    ])

    sample = dataset[0]

    batch = {
        "observation.state": sample["observation.state"].unsqueeze(0).float(),
        "observation.images.top": sample["observation.images.top"].unsqueeze(0).float(),
        "task": [TASK],
    }

    print("Loading model...")
    start = time.time()

    policy = SmolVLAPolicy.from_pretrained(str(CHECKPOINT))
    policy.eval()
    policy.to(DEVICE)

    print(f"Model loaded in {time.time() - start:.2f}s")

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=str(CHECKPOINT),
        preprocessor_overrides={
            "device_processor": {"device": DEVICE},
            "rename_observations_processor": {
                "rename_map": {
                    "observation.images.top": "observation.images.camera1"
                }
            },
        },
    )

    print("\nRunning inference...")
    start = time.time()

    with torch.inference_mode():
        processed = preprocessor(batch)
        policy.reset()
        prediction = policy.predict_action_chunk(processed)
        prediction = postprocessor(prediction)

    print(f"Inference time: {time.time() - start:.2f}s")

    prediction = prediction[0].detach().cpu().float()

    if prediction.shape != ground_truth.shape:
        raise RuntimeError(
            f"Shape mismatch: prediction={prediction.shape}, "
            f"expert={ground_truth.shape}"
        )

    error = prediction - ground_truth

    mae = error.abs().mean(dim=0)
    rmse = error.square().mean(dim=0).sqrt()

    baseline = ground_truth[0].unsqueeze(0).expand_as(ground_truth)
    baseline_mae = (baseline - ground_truth).abs().mean()

    print("\n========== ACTION COMPARISON ==========")
    print(f"{'Dimension':<14} {'MAE':>12} {'RMSE':>12} {'Expert min':>12} {'Expert max':>12} {'Pred min':>12} {'Pred max':>12}")

    for i, name in enumerate(NAMES):
        print(
            f"{name:<14} "
            f"{mae[i].item():>12.5f} "
            f"{rmse[i].item():>12.5f} "
            f"{ground_truth[:, i].min().item():>12.5f} "
            f"{ground_truth[:, i].max().item():>12.5f} "
            f"{prediction[:, i].min().item():>12.5f} "
            f"{prediction[:, i].max().item():>12.5f}"
        )

    print("\nFirst expert action:")
    print(np.round(ground_truth[0].numpy(), 4))

    print("\nFirst predicted action:")
    print(np.round(prediction[0].numpy(), 4))

    print("\nLast expert action:")
    print(np.round(ground_truth[-1].numpy(), 4))

    print("\nLast predicted action:")
    print(np.round(prediction[-1].numpy(), 4))

    print("\nOverall model MAE:", round(error.abs().mean().item(), 5))
    print("Overall model RMSE:", round(error.square().mean().sqrt().item(), 5))
    print("Constant-initial-action baseline MAE:", round(baseline_mae.item(), 5))

    print("\n========== EVALUATION COMPLETE ==========")


if __name__ == "__main__":
    main()
