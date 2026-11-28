
from pathlib import Path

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

END_EFFECTOR_SITE = "attachment_site"

# Desired gripper attachment-site position:
# Directly above the cube, with enough clearance.
TARGET_POSITION = np.array([0.55, -0.20, 0.76])   # cube pose + [0.0, 0.0, 0.235]

DAMPING = 0.05
MAX_ITERATIONS = 1500
POSITION_TOLERANCE = 0.005
ORIENTATION_TOLERANCE = 0.03


def get_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"Model object not found: {name}")
    return object_id


def orientation_error(current_rotation, target_rotation):
    """Calculate orientation error as a world-frame rotation vector."""
    error = np.zeros(3)

    for i in range(3):
        error += np.cross(
            current_rotation[:, i],
            target_rotation[:, i]
        )

    return 0.5 * error


def solve_ik(model, data, site_id, joint_ids, dof_addresses,
             qpos_addresses, target_position, target_rotation):

    # model.nv = number of velocity degrees of freedom
    jacp = np.zeros((3, model.nv)) # Translational (position) Jacobian
    jacr = np.zeros((3, model.nv)) # Rotational (orientation) Jacobian

    for iteration in range(MAX_ITERATIONS):

        mujoco.mj_forward(model, data)

        current_position = data.site_xpos[site_id].copy()
        current_rotation = data.site_xmat[site_id].reshape(3, 3).copy()

        position_error = target_position - current_position # 1x3
        rotation_error = orientation_error(
            current_rotation, target_rotation
        )

        position_distance = np.linalg.norm(position_error)
        orientation_distance = np.linalg.norm(rotation_error)

        if (position_distance < POSITION_TOLERANCE
                and orientation_distance < ORIENTATION_TOLERANCE):
            return True, iteration, position_distance, orientation_distance

        """
        computes the 3D translational and rotational Jacobian matrices of a specific site (a reference point attached to a body, like a robot's end-effector) in the world frame.
        It writes the results in-place into the jacp and jacr arrays you pass in, mapping joint velocities (q^.) to the site's linear and angular velocities (v, w)
        """
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

        # Keep only the six UR5e joint columns.
        Jp = jacp[:, dof_addresses]
        Jr = jacr[:, dof_addresses]

        J = np.vstack((Jp, Jr))
        error = np.concatenate((position_error, rotation_error))

        # Damped least-squares solution.
        A = J @ J.T + (DAMPING ** 2) * np.eye(6)
        delta_q = J.T @ np.linalg.solve(A, error)

        # Limit each iteration to avoid unstable large updates.
        max_step = 0.15
        largest_step = np.max(np.abs(delta_q))

        if largest_step > max_step:
            delta_q *= max_step / largest_step

        # Update only the robot's six joint positions.
        for i, qpos_address in enumerate(qpos_addresses):
            data.qpos[qpos_address] += delta_q[i]

            if model.jnt_limited[joint_ids[i]]:
                lower, upper = model.jnt_range[joint_ids[i]]
                data.qpos[qpos_address] = np.clip(
                    data.qpos[qpos_address], lower, upper
                )

    mujoco.mj_forward(model, data)

    current_position = data.site_xpos[site_id].copy()
    current_rotation = data.site_xmat[site_id].reshape(3, 3).copy()

    position_distance = np.linalg.norm(
        target_position - current_position
    )
    orientation_distance = np.linalg.norm(
        orientation_error(current_rotation, target_rotation)
    )

    return False, MAX_ITERATIONS, position_distance, orientation_distance


def main():
    print("Model XML path: ", MODEL_PATH)
    print("Loading workcell...")
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model) # The current simulation state (joint positions qpos, site positions, etc.) (current joint angles, velocities, forces, and contact points)

    home_id = get_id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)

    cube_id = get_id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")

    cube_loc = data.xpos[cube_id].copy()

    print("Cube position: ", cube_loc)

    site_id = get_id(
        model, mujoco.mjtObj.mjOBJ_SITE, END_EFFECTOR_SITE
    )

    """ 
    joint_ids = A list of integer IDs corresponding to the string names in ROBOT_JOINTS
    """
    joint_ids = [
        get_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in ROBOT_JOINTS
    ]

    """ 
    qpos_addresses = The starting indices in data.qpos (generalized positions) for each joint in joint_ids
    You use these addresses to read or set a joint's angle or position (e.g., data.qpos[qpos_addresses[0]] = 1.57)
    """
    qpos_addresses = [
        model.jnt_qposadr[joint_id] for joint_id in joint_ids
    ]

    """
    dof_addresses = the starting indices in data.qvel (generalized velocities) and data.qfrc_applied (applied forces) for each joint. 
    You use these addresses to read joint speeds or apply torques/forces (e.g., data.qvel[dof_addresses[0]])
    """
    dof_addresses = [
        model.jnt_dofadr[joint_id] for joint_id in joint_ids
    ]

    # Preserve the initial downward-facing orientation.
    target_rotation = (
        data.site_xmat[site_id].reshape(3, 3).copy()
    )

    print("\n========== IK TEST ==========")
    print("Initial position:", data.site_xpos[site_id].round(4))
    print("Target position:", TARGET_POSITION)
    print("\nSolving IK...")

    success, iterations, pos_error, rot_error = solve_ik(
        model,
        data,
        site_id,
        joint_ids,
        dof_addresses,
        qpos_addresses,
        TARGET_POSITION,
        target_rotation,
    )

    print("\n========== IK RESULT ==========")
    print("Success:", success)
    print("Iterations:", iterations)
    print(f"Position error: {pos_error:.6f} m")
    print(f"Orientation error: {rot_error:.6f} rad")

    print("\nFinal end-effector position:")
    print(data.site_xpos[site_id].round(4))

    print("\nFinal robot joint angles (degrees):")
    print(np.rad2deg(data.qpos[qpos_addresses]).round(2))

    # Match position actuators to the calculated joint positions.
    # This makes the viewer's robot pose consistent with the IK result.
    for actuator_id, joint_id in enumerate(joint_ids):
        data.ctrl[actuator_id] = data.qpos[
            model.jnt_qposadr[joint_id]
        ]

    mujoco.mj_forward(model, data)

    print("\nLaunching viewer with IK result...")
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()