from pathlib import Path
import time
import numpy as np

import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors


ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    ROOT
    / "models/smolvla_ur5e_v1/ur5e_smolvla_v1/checkpoints/005000/pretrained_model"
)

DATASET_PATH = ROOT / "data/lerobot/ur5e_pick_place_v1"

TASK = "Pick up the red cube and place it in the blue tray."

DEVICE = "cpu"

def main():
    print("\n========== SMOLVLA INFERENCE TEST ==========")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    # 1. Load one real demonstration sample
    print("\n[1/5] Loading dataset...")
    dataset = LeRobotDataset(
        repo_id="ur5e_pick_place_v1",
        root=DATASET_PATH,
    )

    sample = dataset[0]

    state = sample["observation.state"].unsqueeze(0).float()
    image = sample["observation.images.top"].unsqueeze(0).float()

    batch = {
        "observation.state": state,
        "observation.images.top": image,
        "task": [TASK],
    }

    print("Dataset frames:", len(dataset))
    print("State shape:", tuple(state.shape))
    print("Image shape:", tuple(image.shape))
    print("Task:", TASK)

    # 2. Load fine-`tuned` policy
    print("\n[2/5] Loading fine-tuned SmolVLA...")
    start = time.time()

    policy = SmolVLAPolicy.from_pretrained(str(CHECKPOINT))
    policy.eval()
    policy.to(DEVICE)

    print(f"Policy loaded in {time.time() - start:.2f}s")
    print("Parameters:", sum(p.numel() for p in policy.parameters()))
    print("Device:", DEVICE)

    # 3. Load the checkpoint's saved processors
    print("\n[3/5] Loading pre/post-processors...")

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

    # 4. Preprocess and predict
    print("\n[4/5] Running model inference...")

    start = time.time()

    with torch.inference_mode():
        processed_batch = preprocessor(batch)

        print("Processed keys:", list(processed_batch.keys()))

        policy.reset()
        predicted_chunk = policy.predict_action_chunk(processed_batch)

        # Convert model outputs back to dataset action units
        actions = postprocessor(predicted_chunk)

    time_elapsed = time.time() - start

    print(f"Inference time: {time_elapsed:.2f}s")
    print("Raw prediction shape:", tuple(predicted_chunk.shape))
    print("Unnormalized action shape:", tuple(actions.shape))

    # 5. Validate output
    print("\n[5/5] Validating predictions...")

    actions = actions.detach().cpu()

    print("All finite:", bool(torch.isfinite(actions).all()))
    print("First predicted action:")
    # print(actions[0, 0].numpy())
    print(np.array2string(actions[0, 0].numpy(), formatter={'float_kind': lambda x: f"{x:.4f}"}))

    print("\nPredicted action chunk:")
    print(actions[0].numpy())

    # Compare with demonstration action range
    demo_action = sample["action"].float()

    print("\nDemonstration actions: ")
    print(demo_action.float())

    print("\nDemonstration action range:")
    print("Min:", demo_action.min().item())
    print("Max:", demo_action.max().item())

    print("\nPredicted action range:")
    print("Min:", actions.min().item())
    print("Max:", actions.max().item())

    if not torch.isfinite(actions).all():
        raise RuntimeError("Model produced NaN or infinite actions.")

    if actions.shape[-1] != 8:
        raise RuntimeError(
            f"Expected 8 action dimensions, got {actions.shape[-1]}"
        )

    print("\n========== INFERENCE TEST PASSED ==========")
    print("Fine-tuned SmolVLA successfully produced 8D actions.")


if __name__ == "__main__":
    main()