
from pathlib import Path
import mujoco

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "assets" / "workcell.xml"


def get_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"Object not found: {name}")
    return object_id


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    home_id = get_id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)

    site_id = get_id(
        model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site"
    )

    cube_id = get_id(
        model, mujoco.mjtObj.mjOBJ_BODY, "red_cube"
    )

    print("\n========== KINEMATICS INSPECTION ==========")

    print("\nRobot end-effector site:")
    print("Position:", data.site_xpos[site_id].round(4))

    rotation = data.site_xmat[site_id].reshape(3, 3)
    print("\nRotation matrix:")
    print(rotation.round(4))

    print("\nGripper local axes in world coordinates:")
    print("Local X:", rotation[:, 0].round(4))
    print("Local Y:", rotation[:, 1].round(4))
    print("Local Z:", rotation[:, 2].round(4))

    print("\nRed cube:")
    print("Position:", data.xpos[cube_id].round(4))

    print("\nTray target:")
    print("Approximate center: [0.65, 0.12, 0.52]")

    print("\nRobot joint positions:")
    print(data.qpos[:6].round(4))


if __name__ == "__main__":
    main()