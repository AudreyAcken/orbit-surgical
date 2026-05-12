# Copyright (c) 2024, The ORBIT-Surgical Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from omni.isaac.lab.assets import RigidObject
from omni.isaac.lab.managers import SceneEntityCfg
from omni.isaac.lab.utils.math import subtract_frame_transforms

if TYPE_CHECKING:
    from omni.isaac.lab.envs import ManagerBasedRLEnv


def depth_image(
    env: ManagerBasedRLEnv,
    camera_name: str = "tiled_camera",
    near_clip: float = 0.05,
    far_clip: float = 0.5,
) -> torch.Tensor:
    """Normalized flattened depth image from tiled camera. Returns (num_envs, H*W)."""
    from omni.isaac.lab.sensors import TiledCamera
    camera: TiledCamera = env.scene[camera_name]
    depth = camera.data.output["depth"][..., 0]  # (num_envs, H, W)
    depth = torch.clamp(depth, near_clip, far_clip)
    depth = (depth - near_clip) / (far_clip - near_clip)
    return depth.reshape(depth.shape[0], -1)


def rgb_image(
    env: ManagerBasedRLEnv,
    camera_name: str = "tiled_camera",
) -> torch.Tensor:
    """Normalized flattened RGB image from tiled camera. Returns (num_envs, H*W*3)."""
    from omni.isaac.lab.sensors import TiledCamera
    camera: TiledCamera = env.scene[camera_name]
    rgb = camera.data.output["rgb"][..., :3].float() / 255.0  # (num_envs, H, W, 3)
    return rgb.reshape(rgb.shape[0], -1)


def contact_forces(
    env: ManagerBasedRLEnv,
    sensor_name: str = "contact_sensor",
    max_force: float = 1.0,
) -> torch.Tensor:
    """Net contact forces on all sensor bodies, normalized and flattened. Returns (num_envs, B*3)."""
    from omni.isaac.lab.sensors import ContactSensor
    sensor: ContactSensor = env.scene[sensor_name]
    forces = sensor.data.net_forces_w  # (num_envs, B, 3)
    return (forces / max_force).reshape(forces.shape[0], -1)


def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """The position of the object in the robot's root frame."""
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    object_pos_w = object.data.root_pos_w[:, :3]
    object_pos_b, _ = subtract_frame_transforms(
        robot.data.root_state_w[:, :3], robot.data.root_state_w[:, 3:7], object_pos_w
    )
    return object_pos_b
