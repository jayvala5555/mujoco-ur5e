
from pathlib import Path
import time

import numpy as np
import torch

from lerobot.datasets import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors


ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = ROOT / "data/lerobot/ur5e_pick_place_v1"

CHECKPOINT = (
    ROOT
    / "models/smolvla_ur5e_v1/ur5e_smolvla_v1"
    / "checkpoints/005000/pretrained_model"
)

TASK = "Pick up the red cube and place it in the blue tray."

# Representative points in the expert demonstration.
TEST_FRAMES = {
    "Initial": 0,
    "Approach": 25,
    # "Descent": 55,
    # "Lift": 105,
    # "Tray placement": 155,
}

COMPARE_ACTIONS = 50

torch.set_num_threads(4)
torch.set_num_interop_threads(1)


def main():
    print("\n========== STAGE-WISE SMOLVLA EVALUATION ==========")

    print("\n[1] Loading dataset...")

    dataset = LeRobotDataset(
        repo_id="local/ur5e_pick_place",
        root=DATASET_PATH,
    )

    print("Frames:", len(dataset))

    print("\n[2] Loading model...")

    policy = SmolVLAPolicy.from_pretrained(str(CHECKPOINT))
    policy.eval()
    policy.to("cpu")

    config = policy.config

    print("Parameters:", sum(p.numel() for p in policy.parameters()))

    print("\n[3] Loading processors...")

    preprocessor, postprocessor = make_pre_post_processors(
        config,
        pretrained_path=CHECKPOINT,
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {
                "rename_map": {
                    "observation.images.top": "observation.images.camera1"
                }
            },
        },
    )

    print("\n[4] Evaluating expert trajectory stages...")

    results = []

    for stage, frame_index in TEST_FRAMES.items():

        print(f"\n--- {stage}: frame {frame_index} ---")

        sample = dataset[frame_index]

        # Convert recorded image to the same format used by rollout.
        image = sample["observation.images.top"]

        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()

        image = np.asarray(image)

        if image.ndim == 3 and image.shape[-1] == 3:
            image = np.transpose(image, (2, 0, 1))

        image = image.astype(np.float32)

        if image.max() > 1.0:
            image /= 255.0

        state = sample["observation.state"]

        if isinstance(state, torch.Tensor):
            state = state.detach().cpu().numpy()

        state = np.asarray(state, dtype=np.float32)

        batch = {
            "observation.images.top":
                torch.from_numpy(image).unsqueeze(0),

            "observation.state":
                torch.from_numpy(state).unsqueeze(0),

            "task": [TASK],
        }

        start = time.time()

        with torch.inference_mode():
            processed = preprocessor(batch)

            policy.reset()

            predicted = policy.predict_action_chunk(processed)

            predicted = postprocessor(predicted)

        elapsed = time.time() - start

        predicted = predicted[0].detach().cpu().numpy()

        # Compare against the actual expert actions immediately
        # following the selected observation.
        count = min(
            COMPARE_ACTIONS,
            len(predicted),
            len(dataset) - frame_index,
        )

        expert_actions = np.stack([
            np.asarray(
                dataset[frame_index + offset]["action"],
                dtype=np.float32,
            )
            for offset in range(count)
        ])

        predicted_actions = predicted[:count]

        
        error = predicted_actions - expert_actions

        mae = np.mean(np.abs(error), axis=0)
        rmse = np.sqrt(np.mean(error ** 2, axis=0))

        print("\nFirst 8 predicted actions:")
        print(np.round(predicted_actions[:8], 4))

        print("\nFirst 8 expert actions:")
        print(np.round(expert_actions[:8], 4))

        # Inspect error over successive portions of the action chunk.
        print("\nError by action window:")

        for start_idx in range(0, count, 10):
            end_idx = min(start_idx + 10, count)

            window_error = (
                predicted_actions[start_idx:end_idx]
                - expert_actions[start_idx:end_idx]
            )

            print(
                f"Actions {start_idx + 1:02d}-{end_idx:02d}: "
                f"MAE = {np.mean(np.abs(window_error)):.5f}"
            )

        # Check whether a one-frame forward alignment improves the error.
        # if count > 1:
        #     shifted_error = (
        #         predicted_actions[:-1] - expert_actions[1:]
        #     )

        #     shifted_mae = np.mean(np.abs(shifted_error))

        #     print(
        #         "\nOne-frame forward alignment MAE:",
        #         round(float(shifted_mae), 5)
        #     )

        print("\nSame-index alignment MAE:", round(float(np.mean(np.abs(error))), 5))

        print(f"Inference: {elapsed:.2f}s")
        print("Compared actions:", count)
        print("MAE per dimension:", np.round(mae, 4))
        print("RMSE per dimension:", np.round(rmse, 4))
        print("Overall MAE:", round(float(np.mean(np.abs(error))), 5))

        results.append((stage, float(np.mean(np.abs(error)))))

    print("\n========== SUMMARY ==========")

    for stage, mae in results:
        print(f"{stage:16s}: MAE = {mae:.5f}")

    print("\nEvaluation completed.")
    

if __name__ == "__main__":
    main()