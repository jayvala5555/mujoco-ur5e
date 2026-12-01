from pathlib import Path

import cv2
import mujoco
import numpy as np

from src.simulation.environment import Workcell

env = Workcell()

renderer = mujoco.Renderer(
    env.model,
    height=480,
    width=640,
)

# Advance simulation slightly.
env.step(100)

renderer.update_scene(
    env.data,
    camera="workcell_camera",
)

image = renderer.render()

print("\n========== RAW MUJOCO CAMERA ==========")
print("Shape:", image.shape)
print("Data type:", image.dtype)
print("Minimum:", image.min())
print("Maximum:", image.max())
print("Mean:", image.mean())
print("Non-black pixels:", np.count_nonzero(image))

output = Path("outputs/camera_test")
output.mkdir(parents=True, exist_ok=True)

cv2.imwrite(
    str(output / "raw_camera.png"),
    cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
)

renderer.close()

print("\nSaved: outputs/camera_test/raw_camera.png")