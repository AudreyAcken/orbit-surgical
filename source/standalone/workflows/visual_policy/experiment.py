"""Shared controls and checkpoint metadata for needle-lift comparisons."""

import json
from pathlib import Path

CAMERAS = ("original", "close", "front")


def add_experiment_args(parser):
    parser.add_argument("--control", choices=("joint", "ik"), default="joint")
    parser.add_argument("--camera", choices=CAMERAS, default="original")
    parser.add_argument("--log_dir", type=str, default=None)


def camera_pose(eye, target=(0.0, 0.0, 0.025)):
    import numpy as np
    from scipy.spatial.transform import Rotation

    forward = np.asarray(target) - np.asarray(eye)
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    if abs(forward @ up) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    xyzw = Rotation.from_matrix(np.column_stack((forward, left, up))).as_quat()
    return tuple(float(v) for v in xyzw[[3, 0, 1, 2]])


def configure_experiment(cfg, args):
    if args.control == "ik":
        from omni.isaac.lab.controllers import DifferentialIKControllerCfg
        from omni.isaac.lab.envs.mdp.actions import DifferentialInverseKinematicsActionCfg

        cfg.actions.body_joint_pos = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=list(cfg.actions.body_joint_pos.joint_names),
            body_name="psm_tool_tip_link",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
            scale=(0.01, 0.01, 0.01, 0.1, 0.1, 0.1),
        )
    if hasattr(cfg.scene, "tiled_camera") and args.camera != "original":
        eye = {"close": (0.10, 0.10, 0.24), "front": (0.22, 0.0, 0.24)}[args.camera]
        cfg.scene.tiled_camera.offset.pos = eye
        cfg.scene.tiled_camera.offset.rot = camera_pose(eye)


def save_metadata(log_dir, args, seed):
    path = Path(log_dir) / "experiment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema": 2,
        "control": args.control,
        "camera": args.camera,
        "task": args.task,
        "seed": seed,
        "image_layout": "HWC_flat_to_NCHW",
        "visual_target_command": True,
        "teacher_path": getattr(args, "teacher_path", None),
        "distill_coef": getattr(args, "distill_coef", None),
    }
    path.write_text(json.dumps(data, indent=2) + "\n")


def check_checkpoint(path, args, *, teacher=False):
    metadata = Path(path).parent / "experiment.json"
    if not metadata.exists():
        raise ValueError(f"Missing {metadata}. Retrain with explicit experiment metadata; old action meanings are ambiguous.")
    data = json.loads(metadata.read_text())
    if data["control"] != args.control:
        raise ValueError(f"Checkpoint uses {data['control']} commands, requested {args.control}.")
    if teacher:
        if data["task"] != "Isaac-Lift-Needle-PSM-v0":
            raise ValueError("Teacher must be trained on privileged needle-lift observations.")
    elif data["schema"] != 2 or data["camera"] != args.camera or data["task"] != args.task:
        raise ValueError("Checkpoint observation schema, camera, or task does not match this experiment.")
    return data
