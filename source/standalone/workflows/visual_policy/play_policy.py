"""
Evaluate a trained needle lift policy and optionally record a rollout video.

Supports all three model types:
  mlp     - privileged MLP baseline (Isaac-Lift-Needle-PSM-v0)
  cnn     - RGB CNN PPO (Isaac-Lift-Needle-PSM-Camera-v0)
  distill - teacher/student distillation (Isaac-Lift-Needle-PSM-Distill-v0)

Usage:
  isaaclab.sh -p play_policy.py --model_type mlp --checkpoint logs/rsl_rl/needle_lift/.../model_3000.pt
  isaaclab.sh -p play_policy.py --model_type cnn --checkpoint logs/rsl_rl/needle_lift_rgb_cnn/.../model_1000.pt --video
  isaaclab.sh -p play_policy.py --model_type distill --checkpoint logs/rsl_rl/needle_lift_distill/.../model_1000.pt --video
"""

import argparse
import sys
import os

from omni.isaac.lab.app import AppLauncher

sys.path.insert(0, "source/standalone/workflows/rsl_rl")
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate a trained needle lift policy.")
parser.add_argument("--model_type", type=str, required=True, choices=["mlp", "cnn", "distill"])
parser.add_argument("--load_path", type=str, required=True, help="Path to model .pt checkpoint.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_episodes", type=int, default=50, help="Total episodes to evaluate across all envs.")
parser.add_argument("--video", action="store_true", help="Record rollout video.")
parser.add_argument("--video_length", type=int, default=150, help="Max steps per video clip.")
parser.add_argument("--video_dir", type=str, default="videos", help="Output folder for videos.")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--save_images", action="store_true", help="Save camera frames every N steps.")
parser.add_argument("--save_images_interval", type=int, default=10, help="Save a frame every N steps.")
parser.add_argument("--render", action="store_true", help="Enable viewer for visual inspection (noVNC).")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

args_cli.enable_cameras = args_cli.model_type in ("cnn", "distill") or args_cli.video
args_cli.headless = not args_cli.render

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import traceback
import gymnasium as gym
import torch
import numpy as np
from PIL import Image

from rsl_rl.runners import OnPolicyRunner
import rsl_rl.runners.on_policy_runner as _runner_mod

import omni.isaac.lab_tasks  # noqa: F401
from omni.isaac.lab_tasks.utils import parse_env_cfg
from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import orbit.surgical.tasks  # noqa: F401

sys.path.insert(0, "source/standalone/workflows/visual_policy")

TASK_MAP = {
    "mlp":    "Isaac-Lift-Needle-PSM-v0",
    "cnn":    "Isaac-Lift-Needle-PSM-Camera-v0",
    "distill": "Isaac-Lift-Needle-PSM-Distill-v0",
}

CNN_POLICY_KWARGS = dict(
    img_height=128, img_width=128, img_channels=3,
    cnn_channels=[16, 32, 64, 128], cnn_output_dim=128,
    actor_hidden_dims=[256, 128, 64], critic_hidden_dims=[256, 128, 64],
)


def patch_and_get_class_name():
    if args_cli.model_type == "cnn":
        from networks.actor_critic_cnn import ActorCriticCNN
        _runner_mod.ActorCriticCNN = ActorCriticCNN
        return "ActorCriticCNN"
    elif args_cli.model_type == "distill":
        from networks.actor_critic_cnn import ActorCriticAsymmetric
        _runner_mod.ActorCriticAsymmetric = ActorCriticAsymmetric
        return "ActorCriticAsymmetric"
    return None  # mlp: default ActorCritic, no patch needed


def main():
    task = TASK_MAP[args_cli.model_type]
    use_gpu = args_cli.device != "cpu"

    env_cfg = parse_env_cfg(
        task, use_gpu=use_gpu, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    env_cfg.viewer.eye = (0.5, 0.5, 0.5)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.05)
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(task, args_cli)

    class_name = patch_and_get_class_name()
    if class_name:
        agent_cfg.policy.class_name = class_name
        for k, v in CNN_POLICY_KWARGS.items():
            setattr(agent_cfg.policy, k, v)

    render_mode = "rgb_array" if args_cli.video else None
    env = gym.make(task, cfg=env_cfg, render_mode=render_mode)

    if args_cli.video:
        video_dir = os.path.abspath(args_cli.video_dir)
        os.makedirs(video_dir, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_dir,
            episode_trigger=lambda ep_id: ep_id < 3,  # record first 3 episodes
            video_length=args_cli.video_length,
            disable_logger=True,
        )
        print(f"[INFO] Recording videos to: {video_dir}")

    env = RslRlVecEnvWrapper(env)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.load_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs, _ = env.get_observations()
    episode_returns = []
    episode_lengths = []
    episode_lift_steps = []   # steps per episode where needle was above 2cm
    episode_ever_lifted = []  # bool: did needle ever go above 2cm this episode
    current_returns = torch.zeros(args_cli.num_envs, device=args_cli.device)
    current_lengths = torch.zeros(args_cli.num_envs, device=args_cli.device)
    current_lift_steps = torch.zeros(args_cli.num_envs, device=args_cli.device)
    episodes_done = 0
    step_count = 0

    # Access the underlying Isaac Lab env to read object height
    isaac_env = env.unwrapped
    LIFT_HEIGHT = 0.02  # 2 cm, matches lifting_object reward threshold

    if args_cli.save_images:
        img_dir = os.path.abspath("sample_images")
        os.makedirs(img_dir, exist_ok=True)
        print(f"[INFO] Saving camera frames to: {img_dir}", flush=True)

    print(f"[INFO] Evaluating {args_cli.num_episodes} episodes with {args_cli.num_envs} envs...", flush=True)
    try:
        while episodes_done < args_cli.num_episodes:
            with torch.inference_mode():
                actions = policy(obs)
                obs, rewards, dones, _ = env.step(actions)

            current_returns += rewards
            current_lengths += 1
            step_count += 1

            # Track how many steps the needle is above the lift threshold
            object_z = isaac_env.scene["object"].data.root_pos_w[:, 2]
            current_lift_steps += (object_z > LIFT_HEIGHT).float()

            # Save camera frame from env 0
            if args_cli.save_images and step_count % args_cli.save_images_interval == 0:
                try:
                    cam = isaac_env.scene["tiled_camera"]
                    rgb = cam.data.output["rgb"][0].cpu().numpy()  # [H, W, 3 or 4]
                    rgb = rgb[:, :, :3]
                    if rgb.max() <= 1.0:
                        rgb = (rgb * 255)
                    img = Image.fromarray(rgb.astype(np.uint8))
                    lifted = object_z[0].item() > LIFT_HEIGHT
                    img.save(os.path.join(img_dir, f"step_{step_count:04d}_{'LIFTED' if lifted else 'down'}.png"))
                except Exception as e:
                    print(f"[WARN] Could not save image at step {step_count}: {e}", flush=True)

            if step_count % 50 == 0:
                print(f"[INFO] step={step_count}, episodes_done={episodes_done}", flush=True)

            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
            if done_indices.dim() == 0:
                done_indices = done_indices.unsqueeze(0)
            for i in done_indices:
                lift_steps = current_lift_steps[i].item()
                episode_returns.append(current_returns[i].item())
                episode_lengths.append(current_lengths[i].item())
                episode_lift_steps.append(lift_steps)
                episode_ever_lifted.append(lift_steps > 0)
                current_returns[i] = 0.0
                current_lengths[i] = 0.0
                current_lift_steps[i] = 0.0
                episodes_done += 1
                if episodes_done >= args_cli.num_episodes:
                    break
    except Exception:
        print("[ERROR] Exception during eval loop:", flush=True)
        traceback.print_exc()

    if episode_returns:
        mean_ret = np.mean(episode_returns)
        std_ret = np.std(episode_returns)
        mean_len = np.mean(episode_lengths)
        success_rate = np.mean(episode_ever_lifted) * 100
        mean_lift_steps = np.mean(episode_lift_steps)

        print(f"\n{'='*52}", flush=True)
        print(f"  model_type  : {args_cli.model_type}", flush=True)
        print(f"  checkpoint  : {os.path.basename(args_cli.load_path)}", flush=True)
        print(f"  episodes    : {len(episode_returns)}", flush=True)
        print(f"  mean return : {mean_ret:.2f} ± {std_ret:.2f}", flush=True)
        print(f"  mean length : {mean_len:.1f} steps  (max=100)", flush=True)
        print(f"  lift success: {success_rate:.1f}%  ({sum(episode_ever_lifted)}/{len(episode_ever_lifted)} episodes)", flush=True)
        print(f"  lifted steps: {mean_lift_steps:.1f} / 100 steps avg", flush=True)
        print(f"{'='*52}\n", flush=True)
    else:
        print("[WARN] No episodes completed — check for errors above.", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
