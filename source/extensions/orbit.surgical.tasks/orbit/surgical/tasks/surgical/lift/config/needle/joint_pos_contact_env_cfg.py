# Copyright (c) 2024, The ORBIT-Surgical Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from omni.isaac.lab.managers import ObservationGroupCfg as ObsGroup
from omni.isaac.lab.managers import ObservationTermCfg as ObsTerm
from omni.isaac.lab.sensors import ContactSensorCfg
from omni.isaac.lab.utils import configclass

from orbit.surgical.tasks.surgical.lift import mdp
from orbit.surgical.tasks.surgical.lift.config.needle.joint_pos_env_cfg import NeedleLiftEnvCfg


@configclass
class ContactObservationsCfg:
    """Observations for contact-based policy: proprioceptive + gripper contact forces."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        # Net contact forces on each gripper finger (2 bodies × 3D = 6 values)
        contact_forces = ObsTerm(
            func=mdp.contact_forces,
            params={"sensor_name": "contact_sensor", "max_force": 1.0},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class NeedleLiftContactEnvCfg(NeedleLiftEnvCfg):
    """Needle lift env with gripper contact force observations instead of privileged state."""

    def __post_init__(self):
        super().__post_init__()

        # Enable contact sensors on the PSM robot
        self.scene.robot.spawn.activate_contact_sensors = True

        # Contact sensor on both gripper finger links (2 bodies × 3D = 6 values)
        self.scene.contact_sensor = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/psm_tool_gripper.*_link",
            history_length=1,
            debug_vis=False,
        )

        # Replace privileged observations with contact-based observations
        self.observations = ContactObservationsCfg()


@configclass
class NeedleLiftContactEnvCfg_PLAY(NeedleLiftContactEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
