from pathlib import Path

import mujoco


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "assets" / "workcell.xml"

TRAY_GEOMS = [
    "tray_bottom",
    "tray_left_wall",
    "tray_right_wall",
    "tray_front_wall",
    "tray_back_wall",
]


class Workcell:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, render_every=10):
        self.model_path = Path(model_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)

        self.render_every = render_every
        self.viewer = None
        self.step_count = 0

        self.sample_callback = None
        self.sample_every_n_steps = 25

        self.home_id = self._id(mujoco.mjtObj.mjOBJ_KEY, "home")
        self.cube_body_id = self._id(
            mujoco.mjtObj.mjOBJ_BODY, "red_cube"
        )
        self.cube_joint_id = self._id(
            mujoco.mjtObj.mjOBJ_JOINT, "cube_free_joint"
        )

        self.cube_qpos_address = self.model.jnt_qposadr[
            self.cube_joint_id
        ]

        self.tray_geom_ids = {
            name: self._id(mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in TRAY_GEOMS
        }

        self.default_tray_positions = {
            name: self.model.geom_pos[geom_id].copy()
            for name, geom_id in self.tray_geom_ids.items()
        }

        self.default_cube_position = None

        self.reset()

        self.default_cube_position = (
            self.data.qpos[
                self.cube_qpos_address:self.cube_qpos_address + 3
            ].copy()
        )

    def _id(self, object_type, name):
        object_id = mujoco.mj_name2id(
            self.model, object_type, name
        )
        if object_id < 0:
            raise ValueError(f"Model object not found: {name}")
        return object_id

    def reset(self, cube_position=None, tray_position=None):
        mujoco.mj_resetDataKeyframe(
            self.model, self.data, self.home_id
        )

        # Keep actuator targets aligned with the reset joint positions.
        self.data.ctrl[:6] = self.data.qpos[:6]
        self.data.ctrl[6:8] = 0.0

        if cube_position is not None:
            address = self.cube_qpos_address
            self.data.qpos[address:address + 3] = cube_position
            self.data.qpos[address + 3:address + 7] = [1, 0, 0, 0]

        # Restore tray geometry before applying a new offset.
        for name, geom_id in self.tray_geom_ids.items():
            self.model.geom_pos[geom_id] = (
                self.default_tray_positions[name]
            )

        if tray_position is not None:
            dx = tray_position[0] - 0.65
            dy = tray_position[1] - 0.12

            for geom_id in self.tray_geom_ids.values():
                self.model.geom_pos[geom_id][0] += dx
                self.model.geom_pos[geom_id][1] += dy

        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0

        if self.sample_callback is not None:
            self.sample_callback()

    def set_viewer(self, viewer):
        self.viewer = viewer

    def step(self, steps=1):
        for _ in range(steps):
            if self.viewer is not None and not self.viewer.is_running():
                return False

            mujoco.mj_step(self.model, self.data)
            self.step_count += 1

            if (self.sample_callback is not None 
                and self.step_count % self.sample_every_n_steps == 0):
                self.sample_callback()

            if (self.viewer is not None and self.step_count % self.render_every == 0):
                self.viewer.sync()

        return True

    def get_cube_position(self):
        return self.data.xpos[self.cube_body_id].copy()

    def get_joint_positions(self, joint_names):
        positions = []
        for name in joint_names:
            joint_id = self._id(mujoco.mjtObj.mjOBJ_JOINT, name)
            address = self.model.jnt_qposadr[joint_id]
            positions.append(self.data.qpos[address])
        return positions