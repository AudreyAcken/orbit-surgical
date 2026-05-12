# Copyright (c) 2024, The ORBIT-Surgical Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.managers import ObservationGroupCfg as ObsGroup
from omni.isaac.lab.managers import ObservationTermCfg as ObsTerm
from omni.isaac.lab.sensors import TiledCameraCfg
from omni.isaac.lab.utils import configclass

from orbit.surgical.tasks.surgical.lift import mdp
from orbit.surgical.tasks.surgical.lift.config.needle.joint_pos_env_cfg import NeedleLiftEnvCfg


@configclass
class CameraObservationsCfg:
    """Observations for camera-based policy: proprioceptive + RGB image (no privileged state)."""

    @configclass
    class PolicyCfg(ObsGroup):
        # Proprioceptive — available on real robot
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        # RGB image — replaces privileged object_position and target_object_position
        rgb = ObsTerm(func=mdp.rgb_image, params={"camera_name": "tiled_camera"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class NeedleLiftCameraEnvCfg(NeedleLiftEnvCfg):
    """Needle lift env with depth camera observation instead of privileged state."""

    def __post_init__(self):
        super().__post_init__()

        # Camera at eye=(0.15, 0.15, 0.35) looking at (0, 0, 0) — ~58 deg down.
        # Quaternion computed by lookat_to_quat_world (see compute_camera_quat.py).
        self.scene.tiled_camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            offset=TiledCameraCfg.OffsetCfg(
                pos=(0.15, 0.15, 0.35),
                rot=(0.3334, 0.4534, 0.1878, -0.8050),
                convention="world",
            ),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 0.8),
            ),
            width=128,
            height=128,
        )

        # Replace privileged observations with camera-based observations
        self.observations = CameraObservationsCfg()


@configclass
class NeedleLiftCameraEnvCfg_PLAY(NeedleLiftCameraEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
