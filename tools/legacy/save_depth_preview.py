"""Save depth and RGB image previews from the TiledCamera."""

import argparse
from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys
import gymnasium as gym
import numpy as np
import torch
from PIL import Image

import omni.isaac.lab_tasks  # noqa: F401
from omni.isaac.lab_tasks.utils import parse_env_cfg

import orbit.surgical.tasks  # noqa: F401

DEPTH_PATH = "/home/audreyacken/depth_preview.png"
RGB_PATH   = "/home/audreyacken/rgb_preview.png"

print("[1/5] Creating env..."); sys.stdout.flush()
env_cfg = parse_env_cfg("Isaac-Lift-Needle-PSM-Camera-v0", use_gpu=True, num_envs=1)
env = gym.make("Isaac-Lift-Needle-PSM-Camera-v0", cfg=env_cfg)
env.reset()

cam = env.unwrapped.scene["tiled_camera"]

print("[2/5] Collecting 5 sample frames..."); sys.stdout.flush()
for i in range(5):
    for _ in range(20):
        env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))

    rgb = cam.data.output["rgb"][0, ..., :3].cpu().numpy()
    if rgb.max() <= 1.0:
        rgb = (rgb * 255)
    rgb = rgb.astype(np.uint8)
    path = f"/home/audreyacken/rgb_sample_{i}.png"
    Image.fromarray(rgb).save(path)
    print(f"      saved {path}"); sys.stdout.flush()

print("[5/5] Done."); sys.stdout.flush()

env.close()
simulation_app.close()
