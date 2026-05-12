"""Run the camera env for a few steps and save depth images to PNG."""

"""Launch Isaac Sim Simulator first."""

import argparse
from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--num_steps", type=int, default=5)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch
import numpy as np
import os

import omni.isaac.lab_tasks  # noqa: F401
from omni.isaac.lab_tasks.utils import parse_env_cfg
import orbit.surgical.tasks  # noqa: F401


def save_depth_png(depth_tensor, path):
    """Save a (H, W) normalized depth tensor as a grayscale PNG."""
    import PIL.Image
    arr = (depth_tensor.cpu().numpy() * 255).astype(np.uint8)
    PIL.Image.fromarray(arr, mode="L").save(path)


def main():
    use_gpu = args_cli.device != "cpu"
    env_cfg = parse_env_cfg(
        "Isaac-Lift-Needle-PSM-Camera-v0",
        use_gpu=use_gpu,
        num_envs=args_cli.num_envs,
        use_fabric=True,
    )
    env = gym.make("Isaac-Lift-Needle-PSM-Camera-v0", cfg=env_cfg)

    os.makedirs("depth_images", exist_ok=True)

    env.reset()

    for step in range(args_cli.num_steps):
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        obs, _, _, _, _ = env.step(actions)

        # obs["policy"] shape: (num_envs, 16403)
        # last 16384 values are the depth image (128x128)
        policy_obs = obs["policy"]
        depth_flat = policy_obs[:, -128*128:]  # (num_envs, 16384)
        depth_images = depth_flat.reshape(args_cli.num_envs, 128, 128)  # (num_envs, H, W)

        for env_idx in range(min(2, args_cli.num_envs)):
            path = f"depth_images/step{step:02d}_env{env_idx}.png"
            save_depth_png(depth_images[env_idx], path)
            print(f"Saved {path} | min={depth_images[env_idx].min():.3f} max={depth_images[env_idx].max():.3f}")

    env.close()
    print(f"\nImages saved to: {os.path.abspath('depth_images/')}")


if __name__ == "__main__":
    main()
    simulation_app.close()
