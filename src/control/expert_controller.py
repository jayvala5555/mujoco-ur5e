
import numpy as np
import mujoco

from src.simulation.environment import Workcell


ROBOT_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

SITE_NAME = "attachment_site"

APPROACH_Z = 0.77
GRASP_Z = 0.62
PLACE_Z = 0.665

DAMPING = 0.05
MAX_IK_ITERATIONS = 1500
POSITION_TOLERANCE = 0.003
ORIENTATION_TOLERANCE = 0.03

TRAJECTORY_STEPS = 500
SETTLE_STEPS = 200


class ExpertController:
    def __init__(self, environment):
        self.env = environment
        self.model = environment.model
        self.data = environment.data

        self.site_id = self._id(
            mujoco.mjtObj.mjOBJ_SITE, SITE_NAME
        )

        self.joint_ids = [
            self._id(mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ROBOT_JOINTS
        ]

        self.qpos_addresses = [
            self.model.jnt_qposadr[joint_id]
            for joint_id in self.joint_ids
        ]

        self.dof_addresses = [
            self.model.jnt_dofadr[joint_id]
            for joint_id in self.joint_ids
        ]

        self.target_rotation = (
            self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        )

        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros((3, self.model.nv))

    def _id(self, object_type, name):
        object_id = mujoco.mj_name2id(
            self.model, object_type, name
        )
        if object_id < 0:
            raise ValueError(f"Model object not found: {name}")
        return object_id

    @staticmethod
    def orientation_error(current, target):
        error = np.zeros(3)
        for i in range(3):
            error += np.cross(current[:, i], target[:, i])
        return 0.5 * error

    def solve_ik(self, target_position):
        target_position = np.asarray(target_position, dtype=float)
        original_qpos = self.data.qpos.copy()

        for _ in range(MAX_IK_ITERATIONS):
            mujoco.mj_forward(self.model, self.data)

            current_position = self.data.site_xpos[
                self.site_id
            ].copy()

            current_rotation = self.data.site_xmat[
                self.site_id
            ].reshape(3, 3).copy()

            pos_error = target_position - current_position
            rot_error = self.orientation_error(
                current_rotation, self.target_rotation
            )

            if (
                np.linalg.norm(pos_error) < POSITION_TOLERANCE
                and np.linalg.norm(rot_error) < ORIENTATION_TOLERANCE
            ):
                solution = self.data.qpos[
                    self.qpos_addresses
                ].copy()

                self.data.qpos[:] = original_qpos
                mujoco.mj_forward(self.model, self.data)
                return solution

            mujoco.mj_jacSite(
                self.model, self.data,
                self.jacp, self.jacr, self.site_id
            )

            J = np.vstack((
                self.jacp[:, self.dof_addresses],
                self.jacr[:, self.dof_addresses],
            ))

            error = np.concatenate((pos_error, rot_error))
            A = J @ J.T + (DAMPING ** 2) * np.eye(6)

            delta_q = J.T @ np.linalg.solve(A, error)

            max_step = 0.15
            largest_step = np.max(np.abs(delta_q))

            if largest_step > max_step:
                delta_q *= max_step / largest_step

            for i, address in enumerate(self.qpos_addresses):
                self.data.qpos[address] += delta_q[i]

                joint_id = self.joint_ids[i]
                if self.model.jnt_limited[joint_id]:
                    lower, upper = self.model.jnt_range[joint_id]
                    self.data.qpos[address] = np.clip(
                        self.data.qpos[address], lower, upper
                    )

        self.data.qpos[:] = original_qpos
        mujoco.mj_forward(self.model, self.data)

        raise RuntimeError(
            f"IK failed for target {target_position.round(3)}"
        )

    def move_to_pose(self, target_position):
        target_position = np.asarray(target_position, dtype=float)
        target_q = self.solve_ik(target_position)

        start_q = self.data.qpos[self.qpos_addresses].copy()

        print(f"Moving to: {target_position.round(3)}")

        for step in range(1, TRAJECTORY_STEPS + 1):
            alpha = step / TRAJECTORY_STEPS
            command = start_q + alpha * (target_q - start_q)

            self.data.ctrl[:6] = command

            if not self.env.step():
                return False

        return self.env.step(SETTLE_STEPS)

    def set_gripper(self, value, steps=500):
        print("Gripper:", "CLOSE" if value > 0 else "OPEN")

        self.data.ctrl[6] = value
        self.data.ctrl[7] = value

        return self.env.step(steps)

    def run_pick_place(self, cube_xy=(0.55, -0.20),
                       tray_xy=(0.65, 0.12)):

        cube_x, cube_y = cube_xy
        tray_x, tray_y = tray_xy

        try:
            self.env.reset(
                cube_position=(cube_x, cube_y, 0.525),
                tray_position=tray_xy,
            )
            self.target_rotation = (
                self.data.site_xmat[self.site_id].reshape(3, 3).copy()
            )

            print("Starting expert pick-and-place...")

            if not self.set_gripper(0.0):
                raise RuntimeError("Simulation stopped")

            # Approach cube
            if not self.move_to_pose(
                [cube_x, cube_y, APPROACH_Z]
            ):
                raise RuntimeError("Simulation stopped")

            # Descend
            if not self.move_to_pose(
                [cube_x, cube_y, GRASP_Z]
            ):
                raise RuntimeError("Simulation stopped")

            # Grasp
            if not self.set_gripper(0.017):
                raise RuntimeError("Simulation stopped")

            # Lift
            if not self.move_to_pose(
                [cube_x, cube_y, APPROACH_Z]
            ):
                raise RuntimeError("Simulation stopped")

            # Move above tray
            if not self.move_to_pose(
                [tray_x, tray_y, APPROACH_Z]
            ):
                raise RuntimeError("Simulation stopped")

            # Place
            if not self.move_to_pose(
                [tray_x, tray_y, PLACE_Z]
            ):
                raise RuntimeError("Simulation stopped")

            # Release
            if not self.set_gripper(0.0, 1000):
                raise RuntimeError("Simulation stopped")

            # Retreat
            if not self.move_to_pose(
                [tray_x, tray_y, APPROACH_Z]
            ):
                raise RuntimeError("Simulation stopped")

            if not self.env.step(500):
                raise RuntimeError("Simulation stopped")

            final_position = self.env.get_cube_position()

            placed = (
                abs(final_position[0] - tray_x) < 0.09
                and abs(final_position[1] - tray_y) < 0.07
                and 0.53 < final_position[2] < 0.62
            )

            result = {
                "success": bool(placed),
                "final_cube_position": final_position.tolist(),
                "cube_position_init": [cube_x, cube_y],
                "tray_target": [tray_x, tray_y],
                "simulation_steps": self.env.step_count,
            }

            print("\n========== EXPERT CONTROLLER RESULT ==========")
            print("Success:", result["success"])
            print("Final cube position:", np.round(final_position, 4))
            print("Simulation steps:", result["simulation_steps"])

            return result

        except Exception as error:
            print("Expert controller error:", error)
            return {
                "success": False,
                "error": str(error),
                "final_cube_position": (
                    self.env.get_cube_position().tolist()
                ),
                "simulation_steps": self.env.step_count,
            }