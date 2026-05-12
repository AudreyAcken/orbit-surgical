# Copyright (c) 2024, The ORBIT-Surgical Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from omni.isaac.lab.managers import ObservationGroupCfg as ObsGroup
from omni.isaac.lab.managers import ObservationTermCfg as ObsTerm
from omni.isaac.lab.utils import configclass

from orbit.surgical.tasks.surgical.lift import mdp
from orbit.surgical.tasks.surgical.lift.config.needle.joint_pos_camera_env_cfg import NeedleLiftCameraEnvCfg


@configclass
class DistillObservationsCfg:
    """
    Asymmetric observations for teacher/student distillation.
    - policy (actor): RGB image + proprioception  — same as NeedleLiftCameraEnvCfg
    - critic: privileged state (object + target position) + proprioception
      Must match the observation order of the teacher's training env (Isaac-Lift-Needle-PSM-v0).
    """

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        rgb = ObsTerm(func=mdp.rgb_image, params={"camera_name": "tiled_camera"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        # Order matches Isaac-Lift-Needle-PSM-v0 so the teacher checkpoint loads correctly.
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class NeedleLiftDistillEnvCfg(NeedleLiftCameraEnvCfg):
    """Needle lift env for distillation: CNN actor sees RGB, MLP critic sees privileged state."""

    def __post_init__(self):
        super().__post_init__()
        self.observations = DistillObservationsCfg()


@configclass
class NeedleLiftDistillEnvCfg_PLAY(NeedleLiftDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
