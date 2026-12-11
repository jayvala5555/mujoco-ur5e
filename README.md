    
# Vision-Language-Action (VLA) Based Robotic Pick-and-Place using UR5e and MuJoCo

<p align="center">
  <b>Learning-Based Robotic Manipulation | Vision-Language-Action | Simulation</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Robot-UR5e-blue" />
  <img src="https://img.shields.io/badge/Simulation-MuJoCo-orange" />
  <img src="https://img.shields.io/badge/Policy-SmolVLA-purple" />
  <img src="https://img.shields.io/badge/Dataset-LeRobot-green" />
  <img src="https://img.shields.io/badge/Language-Python-yellow" />
</p>

## Overview

This project explores **Vision-Language-Action (VLA) based robotic manipulation** by developing a pick-and-place pipeline for a UR5e robotic arm in the MuJoCo physics simulation environment.

The objective is to enable a robot to understand natural-language task instructions, interpret visual observations of its environment, and generate actions to perform manipulation tasks.

The primary task is:

> **"Pick up the red cube and place it in the blue tray."**

The project combines physics-based robotic simulation, inverse kinematics, scripted expert demonstrations, dataset generation, and fine-tuning of a pretrained Vision-Language-Action model.

Rather than developing a VLA architecture from scratch, this project leverages Hugging Face's pretrained **SmolVLA** model and adapts it to a custom UR5e simulation environment using task-specific demonstrations.

The broader objective is to explore how vision-language-conditioned policies can be integrated into robotic manipulation workflows.

## Project Architecture

The pipeline is organized into the following stages:

```text
              Natural Language Instruction
                         |
                         v
              "Pick up the red cube
               and place it in the tray"
                         |
                         v
                MuJoCo Simulation
                  (UR5e Workcell)
                         |
                +--------+--------+
                |                 |
                v                 v
          Camera Images      Robot State
                |                 |
                +--------+--------+
                         |
                         v
                  SmolVLA Policy
                (Fine-tuned Model)
                         |
                         v
                  Action Prediction
                         |
                         v
                Robot Action Execution
                         |
                         v
               Pick-and-Place Task
                         |
                         v
                 Task Evaluation
```

A separate expert-demonstration pipeline is used to generate training data:

```text
        MuJoCo UR5e Environment
                   |
                   v
          Expert Controller
                   |
                   v
       Scripted Pick-and-Place
             Demonstrations
                   |
                   v
          LeRobot Dataset
                   |
                   v
          SmolVLA Fine-tuning
                   |
                   v
          Fine-tuned Checkpoint
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Robot | Universal Robots UR5e |
| Physics Simulation | MuJoCo 3.2.2 |
| Robot Model | MuJoCo Menagerie |
| Robot Control | Inverse Kinematics |
| AI / VLA Policy | Hugging Face SmolVLA |
| Dataset Framework | Hugging Face LeRobot |
| Deep Learning | PyTorch |
| Numerical Computing | NumPy |
| Visualization | MuJoCo Viewer |

## Implemented Components

### 1. UR5e Simulation Environment

Developed a custom MuJoCo workcell containing:

- UR5e six-degree-of-freedom robotic arm.
- Worktable and simulation environment.
- Dynamic red cube as the manipulation object.
- Placement tray as the target location.
- Camera configuration for visual observations.
- Robot actuation and simulation control.

The environment uses the UR5e model from MuJoCo Menagerie and provides a physics-based environment for developing and testing manipulation behaviours.

### 2. Robot Kinematics and Manipulation

Implemented the robot manipulation pipeline using inverse kinematics and joint-space control.

The initial scripted manipulation pipeline includes:

- Home-position initialization.
- End-effector target generation.
- Inverse kinematics for Cartesian positioning.
- Approach and grasp positioning.
- Object attachment and placement behaviour.
- Return-to-home motion.

The scripted controller serves as an expert policy for generating task demonstrations.

### 3. Expert Demonstration Generation

Developed an expert controller to perform the target pick-and-place task in simulation.

The controller generates demonstrations consisting of robot observations and corresponding actions.

These demonstrations provide task-specific training data for adapting the pretrained SmolVLA model to the custom UR5e environment.

### 4. LeRobot Dataset Generation

Integrated the simulation environment with the Hugging Face LeRobot dataset framework.

Generated a dataset containing:

| Dataset Property | Value |
|---|---:|
| Robot | UR5e |
| Task | Pick-and-place |
| Episodes | 50 |
| Total Frames | 13,450 |
| Recording Frequency | 20 FPS |
| Camera Resolution | 640 × 480 |
| Robot State Shape | (8,) |
| Action Shape | (8,) |
| Camera Feature | `observation.images.top` |
| Dataset Format | LeRobot |

**Task instruction:**

`Pick up the red cube and place it in the blue tray.`

The dataset contains visual observations, robot state information, and corresponding actions collected from scripted demonstrations.

### 5. SmolVLA Integration and Fine-tuning

Integrated Hugging Face's pretrained SmolVLA policy using the LeRobot framework.

The project uses the pretrained SmolVLA model as its foundation and fine-tunes it on the custom UR5e pick-and-place dataset.

Current training milestones:

- Pretrained SmolVLA model successfully loaded.
- Custom LeRobot dataset prepared.
- Fine-tuning pipeline executed.
- 5,000-step training checkpoint generated.
- Checkpoint successfully loaded through the SmolVLA policy API.

The checkpoint is available locally at:

```text
models/
└── smolvla_ur5e_v1/
    └── ur5e_smolvla_v1/
        └── checkpoints/
            └── 005000/
                └── pretrained_model/
```

The fine-tuned policy is intended to map visual observations, robot state, and language instructions to robot action predictions.

## Repository Structure

```text
mujoco-vla-ur5e/
│
├── assets/
│   ├── workcell.xml
│   └── ...
│
├── src/
│   ├── simulation/
│   │   └── environment.py
│   │
│   └── control/
│       └── expert_controller.py
│
├── scripts/
│   ├── run_workcell.py
│   ├── generate_dataset.py
│   └── run_smolvla_rollout.py
│
├── models/
│   └── smolvla_ur5e_v1/
│       └── ...
│
├── README.md
└── ...
```

*The structure above highlights the main project components. Additional configuration, model, and environment files may be present.*

## Getting Started

### Prerequisites

- Ubuntu Linux (development environment: Ubuntu 24.04).
- Python 3.12.
- MuJoCo 3.2.2.
- PyTorch.
- Hugging Face LeRobot with SmolVLA dependencies.
- NVIDIA GPU recommended for model fine-tuning and inference.

### 1. Clone the Repository

```bash
git clone https://github.com/jayvala5555/mujoco-vla-ur5e.git

cd mujoco-vla-ur5e
```

### 2. Set Up the Simulation Environment

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

Install the required MuJoCo and Python dependencies according to the project environment configuration.

### 3. Launch the UR5e Workcell

```bash
python scripts/run_workcell.py
```

This launches the MuJoCo simulation containing the UR5e robotic arm and manipulation environment.

### 4. Generate Demonstrations

The expert controller can be used to generate pick-and-place demonstrations.

```bash
python scripts/generate_dataset.py --episodes 50
```

The generated demonstrations are stored using the LeRobot dataset format.

### 5. SmolVLA Policy

The fine-tuned SmolVLA checkpoint is used for policy inference and evaluation.

The integration and rollout workflow is being developed to connect model predictions with the MuJoCo simulation environment.

Refer to the project scripts and configuration for the current training and inference setup.

## Current Development Status

The project is being developed incrementally, with the following milestones:

| Component | Status |
|---|---|
| MuJoCo environment setup | Completed |
| UR5e robot integration | Completed |
| Custom workcell development | Completed |
| Inverse kinematics | Implemented |
| Scripted pick-and-place controller | Implemented |
| Expert demonstration generation | Completed |
| LeRobot dataset generation | Completed |
| SmolVLA integration | Implemented |
| Fine-tuning on custom dataset | Training checkpoint generated |
| SmolVLA checkpoint loading | Verified |
| MuJoCo VLA inference integration | In progress |
| Autonomous VLA-controlled manipulation | Pending validation |
| Quantitative policy evaluation | Planned |
| Demonstration and evaluation video | Planned |

## Future Work

The next development milestones focus on transitioning from scripted manipulation to autonomous, learning-based robot control.

### 1. Closed-Loop VLA Deployment

- Complete SmolVLA inference integration with MuJoCo.
- Feed live camera observations and robot states into the policy.
- Execute predicted action sequences in the simulation.
- Synchronize policy inference with robot control and simulation stepping.

### 2. Autonomous Pick-and-Place Validation

- Evaluate whether the VLA policy can successfully grasp and place the object.
- Compare learned policy behaviour against the scripted expert controller.
- Investigate failures in object localization, grasping, and placement.

### 3. Dataset Improvements

- Introduce variations in cube position and orientation.
- Increase demonstration diversity.
- Improve robustness to different initial conditions.
- Evaluate the effect of dataset quality and quantity on policy performance.

### 4. Policy Evaluation and Optimization

- Measure task success rate.
- Evaluate grasping and placement accuracy.
- Analyze inference latency and execution time.
- Investigate action prediction stability and generalization.

### 5. Extended Robotic Manipulation

- Multiple-object pick-and-place tasks.
- Language-conditioned task variations.
- More complex manipulation sequences.
- Exploration of additional learning-based robotic control approaches.

## Project Goals

The long-term goal is to build a modular and extensible framework for experimenting with Vision-Language-Action models in robotic manipulation.

This project serves as a foundation for exploring:

- Vision-language-conditioned robotic control.
- Learning from expert demonstrations.
- Foundation models for robotics.
- Autonomous manipulation.
- Simulation-based policy development and evaluation.

## References and Resources

- [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
- [SmolVLA Documentation](https://huggingface.co/docs/lerobot/main/smolvla)
- [SmolVLA Research and Architecture](https://github.com/huggingface/blog/blob/main/smolvla.md)
- [MuJoCo Documentation](https://mujoco.readthedocs.io/)
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
<!-- - [Universal Robots](https://www.universal-robots.com/) -->

## Acknowledgements

This project builds upon the open-source robotics ecosystem, particularly Hugging Face LeRobot, SmolVLA, MuJoCo, and MuJoCo Menagerie.

The objective is to contribute to practical experimentation with learning-based robotic manipulation using accessible simulation tools and open-source models.

---

**Developed by [Jay Vala](https://github.com/jayvala5555)**

*Exploring the intersection of Robotics, Autonomous Systems, and Vision-Language-Action Models.*

<!-- # AI-Enabled Robotic Pick-and-Place

MuJoCo VLA-UR6e

Project goal: Build an AI-enabled robotic pick-and-place system in which a Vision-Language-Action (VLA) model understands a natural-language instruction, observes the robot's environment, and generates actions to control a simulated UR5e robot.

Core task: Given the instruction "Pick up the red cube and place it in the tray", the robot should perceive, pick, transport, and place the cube autonomously.

## Overall Workflow

1. Simulation environment \
MuJoCo + UR5e + workcell + camera

2. Robot control \
Kinematics + trajectory planning + gripper + safety

3. Demonstration generation \
Expert controller + observations + actions + language

4. VLA development \
SmolVLA pretrained model + UR5e embodiment adaptation + fine-tuning

5. Autonomous execution \
Language + image + robot state → predicted action chunks → UR5e

6. Evaluation \
Success rate + execution time + robustness + failure analysis

## Technical Stack

| Component | Technology |
|---|---|
Physics simulation | MuJoCo 3.2.2
Robot | Universal Robots UR5e
Robot model source | Google DeepMind MuJoCo Menagerie
Programming | Python, C++ where useful
Vision | RGB camera, OpenCV
Robot control | MuJoCo actuators, kinematics, trajectory planning
Demonstration dataset | LeRobot dataset format
VLA | Hugging Face SmolVLA
Deep learning | PyTorch
Training | Google Colab free GPU, if available
Version control | Git and GitHub

## Checklist

- [X] Workspace setup.
- [X] Add UR5e Arm model.
- [X] Workcell (Environment) setup.
- [X] Gripper integration.
- [ ] Robot manipulation.

## Initial Pick and Place Implementation

One integrated script [`run_pick_n_place.py`](./scripts/run_pick_n_place.py) with these stages:

1. Move above the cube.
2. Lower the gripper.
3. Close the fingers and grasp.
4. Lift the cube.
5. Move above the tray.
6. Lower and release the cube.
7. Verify its final position. -->