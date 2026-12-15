
from pathlib import Path
import time

import os
import mujoco
import mujoco.viewer
import numpy as np

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_XML = ROOT / "assets/workcell.xml"

CHECKPOINT = (
    ROOT
    / "models/smolvla_ur5e_v1/ur5e_smolvla_v1/checkpoints/005000/pretrained_model"
)

DEVICE = "cpu"

TASK = "Pick up the red cube and place it in the blue tray."

CAMERA_NAME = "workcell_camera"

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

SIM_STEPS_PER_ACTION = 25  # 25 * 0.002 seconds = 0.05 seconds = 20 Hz

# Predict 50 actions, execute only the first 5,
# then capture a fresh observation and replan.
REPLAN_HORIZON = 5

# Total action budget for this experiment.
MAX_EXECUTED_ACTIONS = 50

# Maximum target change per action
# Slower joint target changes for trajectory inspection
MAX_ARM_DELTA = 0.03
MAX_FINGER_DELTA = 0.0015

# Wall-clock delay between successive actions
ACTION_WALL_TIME = 0.05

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


# ============================================================
# MUJOCO HELPERS
# ============================================================

def get_joint_state(model, data):
    """Return the eight joint positions in dataset order."""

    values = []

    for name in JOINT_NAMES:
        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )

        if joint_id < 0:
            raise RuntimeError(f"Joint not found: {name}")

        qpos_address = model.jnt_qposadr[joint_id]
        values.append(data.qpos[qpos_address])

    return np.asarray(values, dtype=np.float32)


def capture_camera(renderer, data):
    """Capture RGB image in HWC (Height, Width, Channel) format."""

    renderer.update_scene(data, camera=CAMERA_NAME)
    image = renderer.render()

    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
        raise RuntimeError(f"Unexpected camera image shape: {image.shape}")

    return image.copy()


def create_observation(state, image):
    """Convert MuJoCo observation into the LeRobot input format."""

    image_tensor = (
        torch.from_numpy(image)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        / 255.0
    )

    state_tensor = torch.from_numpy(state).unsqueeze(0).float()

    return {
        "observation.state": state_tensor,
        "observation.images.top": image_tensor,
        "task": [TASK],
    }


# ============================================================
# ACTION SAFETY
# ============================================================

def prepare_safe_action(model, raw_action, previous_target):
    """Clamp action to actuator ranges and limit target changes."""

    raw_action = np.asarray(raw_action, dtype=np.float64)

    if raw_action.shape != (8,):
        raise RuntimeError(f"Expected 8 actions, got {raw_action.shape}")

    if not np.isfinite(raw_action).all():
        raise RuntimeError("Non-finite action received from SmolVLA.")

    ctrl_low = model.actuator_ctrlrange[:, 0]
    ctrl_high = model.actuator_ctrlrange[:, 1]

    bounded = np.clip(raw_action, ctrl_low, ctrl_high)

    max_delta = np.array(
        [MAX_ARM_DELTA] * 6 + [MAX_FINGER_DELTA] * 2,
        dtype=np.float64,
    )

    safe_target = previous_target + np.clip(
        bounded - previous_target,
        -max_delta,
        max_delta,
    )

    return np.clip(safe_target, ctrl_low, ctrl_high)


def execute_action(model, data, viewer, target):
    """Execute one slowed 20 Hz joint-position action."""

    for _ in range(SIM_STEPS_PER_ACTION):
        data.ctrl[:] = target
        mujoco.mj_step(model, data)

        if not np.isfinite(data.qpos).all():
            raise RuntimeError(
                "Simulation produced invalid joint positions."
            )

    # Update the viewer after this action
    viewer.sync()

    # Slow down playback so the trajectory is easier to inspect
    time.sleep(ACTION_WALL_TIME)

    # """Execute one 20 Hz joint-position action."""
    
    # for _ in range(SIM_STEPS_PER_ACTION):
    #     data.ctrl[:] = target
    #     mujoco.mj_step(model, data)

    #     if not np.isfinite(data.qpos).all():
    #         raise RuntimeError("Simulation produced invalid joint positions.")

    # viewer.sync()


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n========== SMOLVLA MUJOCO ROLLOUT ==========")

    if not MODEL_XML.exists():
        raise FileNotFoundError(MODEL_XML)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    # --------------------------------------------------------
    # Load MuJoCo workcell
    # --------------------------------------------------------

    print("\n[1/5] Loading MuJoCo workcell...")

    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    data = mujoco.MjData(model)

    if model.nu != 8:
        raise RuntimeError(f"Expected 8 actuators, found {model.nu}")

    keyframe_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_KEY,
        "home",
    )

    if keyframe_id < 0:
        raise RuntimeError("Home keyframe not found.")

    mujoco.mj_resetDataKeyframe(model, data, keyframe_id)
    mujoco.mj_forward(model, data)

    print("MuJoCo version:", mujoco.__version__)
    print("Actuators:", model.nu)
    print("Joints:", model.njnt)
    print("Timestep:", model.opt.timestep)

    print("Initial state:", np.round(get_joint_state(model, data), 4))

    # --------------------------------------------------------
    # Load SmolVLA
    # --------------------------------------------------------

    print("\n[2/5] Loading fine-tuned SmolVLA...")

    start = time.time()

    policy = SmolVLAPolicy.from_pretrained(str(CHECKPOINT))
    policy.eval()
    policy.to(DEVICE)

    print(f"Model loaded in {time.time() - start:.2f}s")

    # --------------------------------------------------------
    # Load processors
    # --------------------------------------------------------

    print("\n[3/5] Loading processors...")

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

    policy.reset()

    # --------------------------------------------------------
    # Renderer and viewer
    # --------------------------------------------------------

    print("\n[4/5] Starting simulation viewer...")

    renderer = mujoco.Renderer(
        model,
        height=IMAGE_HEIGHT,
        width=IMAGE_WIDTH,
    )

    cube_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "red_cube",
    )

    # Initialize actuator targets from the actual robot joint positions.
    # Do not assume data.ctrl matches the home keyframe qpos.
    previous_target = get_joint_state(model, data).astype(np.float64)

    # Ensure the position actuators initially hold the robot at home.
    data.ctrl[:] = previous_target

    print("Initial joint positions:", np.round(previous_target, 4))
    print("Initial actuator controls:", np.round(data.ctrl, 4))

    executed_actions = 0
    inference_count = 0

    # --------------------------------------------------------
    # Closed-loop model-controlled rollout
    # --------------------------------------------------------

    print("\n[5/5] Starting SmolVLA-controlled rollout...")
    print("Task:", TASK)
    print("Maximum actions:", MAX_EXECUTED_ACTIONS)
    print("Replanning horizon:", REPLAN_HORIZON)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:

            while (
                executed_actions < MAX_EXECUTED_ACTIONS
                and viewer.is_running()
            ):

                # Capture fresh camera image and state
                state = get_joint_state(model, data)
                image = capture_camera(renderer, data)

                batch = create_observation(state, image)

                # Run policy inference
                inference_start = time.time()

                with torch.inference_mode():

                    # Prepare observation
                    processed = preprocessor(batch)

                    # Reset action queue before generating a fresh chunk
                    policy.reset()

                    # Predict the next 50 actions
                    predicted_chunk = policy.predict_action_chunk(processed)

                    # Convert predictions to environment action values
                    predicted_chunk = postprocessor(predicted_chunk)

                inference_time = time.time() - inference_start

                actions = (
                    predicted_chunk[0]
                    .detach()
                    .cpu()
                    .numpy()
                )

                if actions.ndim != 2 or actions.shape[1] != 8:
                    raise RuntimeError(
                        f"Unexpected action chunk shape: {actions.shape}"
                    )
                
                inference_count += 1

                print("\n" + "=" * 60)
                print(f"REPLAN #{inference_count}")
                print("=" * 60)

                print(f"Inference time: {inference_time:.2f}s")
                print(f"Predicted chunk shape: {actions.shape}")

                print(
                    "Current robot state:",
                    np.round(state, 4),
                )

                print(
                    "Current actuator targets:",
                    np.round(previous_target, 4),
                )

                print(
                    "Current cube position:",
                    np.round(data.xpos[cube_id], 4),
                )

                print("\nFirst 5 predicted actions:")
                print(np.round(actions[:5], 4))

                # Execute only the first part of the predicted chunk
                count = min(
                    REPLAN_HORIZON,
                    len(actions),
                    MAX_EXECUTED_ACTIONS - executed_actions,
                )

                for index in range(count):

                    if not viewer.is_running():
                        break

                    target = prepare_safe_action(
                        model,
                        actions[index],
                        previous_target,
                    )

                    if index == 0:
                        print(
                            "\nFirst action of this replan:"
                            f"\nRaw prediction: {np.round(actions[index], 4)}"
                            f"\nExecuted target: {np.round(target, 4)}"
                            f"\nActual joint state: "
                            f"{np.round(get_joint_state(model, data), 4)}"
                        )

                    # Sim step called here in this function
                    execute_action(
                        model,
                        data,
                        viewer,
                        target,
                    )

                    
                    previous_target = target.copy()
                    executed_actions += 1

                    if executed_actions % 5 == 0:
                        current_state = get_joint_state(model, data)

                        print(
                            f"\nExecuted {executed_actions}/"
                            f"{MAX_EXECUTED_ACTIONS} actions"
                        )

                        print(
                            "Robot state:",
                            np.round(current_state, 4),
                        )

                        print(
                            "Cube position:",
                            np.round(data.xpos[cube_id], 4),
                        )

                if not viewer.is_running():
                    break

    finally:
        renderer.close()

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    final_state = get_joint_state(model, data)

    print("\n========== ROLLOUT RESULTS ==========")

    print("Executed actions:", executed_actions)
    print("Inference calls:", inference_count)
    print("Final joint state:", np.round(final_state, 4))

    if cube_id >= 0:
        print(
            "Final cube position:",
            np.round(data.xpos[cube_id], 4),
        )

    print("Simulation time:", round(data.time, 3), "seconds")

    print("\n========== ROLLOUT FINISHED ==========")

if __name__ == "__main__":
    main()
