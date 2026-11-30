
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "assets" / "workcell.xml"

ROBOT_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

SITE_NAME = "attachment_site"
CUBE_NAME = "red_cube"

# Current workcell coordinates
CUBE_X, CUBE_Y = 0.55, -0.20
TRAY_X, TRAY_Y = 0.65, 0.12

# Gripper attachment site targets
APPROACH_Z = 0.77
GRASP_Z = 0.62
PLACE_Z = 0.665

DAMPING = 0.05
MAX_IK_ITERATIONS = 1500
POSITION_TOLERANCE = 0.003
ORIENTATION_TOLERANCE = 0.03

TRAJECTORY_STEPS = 500


def get_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"Model object not found: {name}")
    return object_id


def orientation_error(current, target):
    error = np.zeros(3)
    for i in range(3):
        error += np.cross(current[:, i], target[:, i])
    return 0.5 * error


def solve_ik(model, data, site_id, joint_ids,
             qpos_addresses, dof_addresses,
             target_position, target_rotation):

    original_qpos = data.qpos.copy()

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for iteration in range(MAX_IK_ITERATIONS):
        mujoco.mj_forward(model, data)

        current_position = data.site_xpos[site_id].copy()
        current_rotation = data.site_xmat[site_id].reshape(3, 3).copy()

        pos_error = target_position - current_position
        rot_error = orientation_error(current_rotation, target_rotation)

        if (np.linalg.norm(pos_error) < POSITION_TOLERANCE
                and np.linalg.norm(rot_error) < ORIENTATION_TOLERANCE):

            solution = data.qpos[qpos_addresses].copy()
            data.qpos[:] = original_qpos
            mujoco.mj_forward(model, data)
            return solution

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

        J = np.vstack((
            jacp[:, dof_addresses],
            jacr[:, dof_addresses],
        ))

        error = np.concatenate((pos_error, rot_error))

        A = J @ J.T + (DAMPING ** 2) * np.eye(6)
        delta_q = J.T @ np.linalg.solve(A, error)

        max_step = 0.15
        largest_step = np.max(np.abs(delta_q))

        if largest_step > max_step:
            delta_q *= max_step / largest_step

        for i, address in enumerate(qpos_addresses):
            data.qpos[address] += delta_q[i]

            joint_id = joint_ids[i]
            if model.jnt_limited[joint_id]:
                lower, upper = model.jnt_range[joint_id]
                data.qpos[address] = np.clip(
                    data.qpos[address], lower, upper
                )

    data.qpos[:] = original_qpos
    mujoco.mj_forward(model, data)

    raise RuntimeError(
        f"IK failed for target {target_position.round(3)}"
    )


def step_simulation(model, data, viewer, steps):
    for i in range(steps):
        if not viewer.is_running():
            return

        mujoco.mj_step(model, data)

        # Render every 10 physics steps instead of every step
        if i % 10 == 0:
            viewer.sync()
        # time.sleep(model.opt.timestep)


def move_to_pose(model, data, viewer, site_id,
                 joint_ids, qpos_addresses, dof_addresses,
                 target_position, target_rotation):

    target_position = np.asarray(target_position, dtype=float)

    target_q = solve_ik(
        model, data, site_id, joint_ids,
        qpos_addresses, dof_addresses,
        target_position, target_rotation,
    )

    start_q = data.qpos[qpos_addresses].copy()

    print(f"Moving to: {target_position.round(3)}")

    for step in range(1, TRAJECTORY_STEPS + 1):
        if not viewer.is_running():
            return

        alpha = step / TRAJECTORY_STEPS
        command = start_q + alpha * (target_q - start_q)

        data.ctrl[:6] = command

        mujoco.mj_step(model, data)

        if step % 10 == 0:
            viewer.sync()
        # time.sleep(model.opt.timestep)
    
    step_simulation(model, data, viewer, 300)


def set_gripper(model, data, viewer, value, steps=400):
    print("Gripper:", "CLOSE" if value > 0 else "OPEN")

    data.ctrl[6] = value
    data.ctrl[7] = value

    step_simulation(
        model, data, viewer, steps
    )

def main():
    print("Loading workcell...")
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    home_id = get_id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)

    site_id = get_id(model, mujoco.mjtObj.mjOBJ_SITE, SITE_NAME)
    cube_id = get_id(model, mujoco.mjtObj.mjOBJ_BODY, CUBE_NAME)

    joint_ids = [
        get_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in ROBOT_JOINTS
    ]

    qpos_addresses = [
        model.jnt_qposadr[joint_id]
        for joint_id in joint_ids
    ]

    dof_addresses = [
        model.jnt_dofadr[joint_id]
        for joint_id in joint_ids
    ]

    target_rotation = data.site_xmat[site_id].reshape(3, 3).copy()

    # Make the actuators hold the keyframe's initial robot pose.
    data.ctrl[:6] = data.qpos[qpos_addresses]

    print("Initial cube position:", data.xpos[cube_id].round(3))
    print("Starting pick-and-place...")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        
        print("Ready! Double-click ANY object (like the robot or cube) in the 3D view to start...")
    
        # viewer.perturb.select becomes > 0 as soon as you double-click any body in the GUI
        while viewer.is_running() and viewer.perturb.select <= 0:
            viewer.sync()
            time.sleep(0.01)

        # Clear the selection highlight so it doesn't interfere with physics
        viewer.perturb.select = 0
        print("Triggered! Starting sequence...")

        # 1. Open gripper
        set_gripper(model, data, viewer, 0.0)

        # 2. Approach cube from above
        move_to_pose(
            model, data, viewer, site_id,
            joint_ids, qpos_addresses, dof_addresses,
            [CUBE_X, CUBE_Y, APPROACH_Z],
            target_rotation,
        )

        # 3. Descend to grasp
        move_to_pose(
            model, data, viewer, site_id,
            joint_ids, qpos_addresses, dof_addresses,
            [CUBE_X, CUBE_Y, GRASP_Z],
            target_rotation,
        )

        # 4. Close gripper and allow contact to settle
        set_gripper(model, data, viewer, 0.017, steps=500)

        # 5. Lift cube
        move_to_pose(
            model, data, viewer, site_id,
            joint_ids, qpos_addresses, dof_addresses,
            [CUBE_X, CUBE_Y, APPROACH_Z],
            target_rotation,
        )

        # 6. Move above tray
        move_to_pose(
            model, data, viewer, site_id,
            joint_ids, qpos_addresses, dof_addresses,
            [TRAY_X, TRAY_Y, APPROACH_Z],
            target_rotation,
        )

        # 7. Lower cube into tray
        move_to_pose(
            model, data, viewer, site_id,
            joint_ids, qpos_addresses, dof_addresses,
            [TRAY_X, TRAY_Y, PLACE_Z],
            target_rotation,
        )

        # 8. Release cube
        set_gripper(model, data, viewer, 0.0, steps=500)

        # 9. Retreat
        move_to_pose(
            model, data, viewer, site_id,
            joint_ids, qpos_addresses, dof_addresses,
            [TRAY_X, TRAY_Y, APPROACH_Z],
            target_rotation,
        )

        # Let the cube settle
        step_simulation(model, data, viewer, 500)

        final_position = data.xpos[cube_id].copy()

        print("\n========== PICK AND PLACE RESULT ==========")
        print("Final cube position:", final_position.round(4))

        placed = (
            abs(final_position[0] - TRAY_X) < 0.09
            and abs(final_position[1] - TRAY_Y) < 0.07
            and 0.53 < final_position[2] < 0.62
        )

        print("Placement successful:", placed)

        print("\nClose the viewer when finished.")

        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()