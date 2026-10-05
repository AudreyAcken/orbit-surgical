"""
Teacher/student distillation for needle lift.

Teacher: pretrained MLP on privileged state (Isaac-Lift-Needle-PSM-v0).
Student: CNN actor (RGB) + MLP critic (privileged state), trained with
         PPO + distillation loss toward the teacher's action predictions.

Usage:
    isaaclab.sh -p train_distill.py --teacher_path /path/to/model_XXXX.pt
"""

import argparse
import sys
import os
import json

from omni.isaac.lab.app import AppLauncher

sys.path.insert(0, "source/standalone/workflows/rsl_rl")
import cli_args  # isort: skip

sys.path.insert(0, "source/standalone/workflows/visual_policy")
from experiment import add_experiment_args, configure_experiment, save_metadata, check_checkpoint

parser = argparse.ArgumentParser(description="Teacher/student distillation for needle lift.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default="Isaac-Lift-Needle-PSM-Distill-v0")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--teacher_path", type=str, required=True, help="Path to teacher checkpoint (.pt).")
parser.add_argument("--distill_coef", type=float, default=0.5, help="Weight of distillation loss.")
add_experiment_args(parser)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch
from datetime import datetime

from rsl_rl.modules import ActorCritic
from rsl_rl.runners import OnPolicyRunner
import rsl_rl.runners.on_policy_runner as _runner_mod

from omni.isaac.lab.envs import ManagerBasedRLEnvCfg
from omni.isaac.lab.utils.io import dump_pickle, dump_yaml

import omni.isaac.lab_tasks  # noqa: F401
from omni.isaac.lab_tasks.utils import get_checkpoint_path, parse_env_cfg
from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import orbit.surgical.tasks  # noqa: F401

sys.path.insert(0, "source/standalone/workflows/visual_policy")
from networks.actor_critic_cnn import ActorCriticAsymmetric
from algorithms.distill_ppo import DistillPPO


_runner_mod.ActorCriticAsymmetric = ActorCriticAsymmetric

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _load_teacher(path: str, num_obs: int, num_actions: int, device: str) -> ActorCritic:
    """Load a pretrained MLP teacher from a checkpoint."""
    teacher = ActorCritic(
        num_actor_obs=num_obs,
        num_critic_obs=num_obs,
        num_actions=num_actions,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    ).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    teacher.load_state_dict(checkpoint["model_state_dict"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[INFO]: Loaded teacher from {path}")
    return teacher


def main():
    env_cfg: ManagerBasedRLEnvCfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    configure_experiment(env_cfg, args_cli)
    env_cfg.seed = agent_cfg.seed
    agent_cfg.device = args_cli.device
    agent_cfg.experiment_name = "needle_lift_distill"


    agent_cfg.policy.class_name = "ActorCriticAsymmetric"
    agent_cfg.policy.img_height = 128
    agent_cfg.policy.img_width = 128
    agent_cfg.policy.img_channels = 3
    agent_cfg.policy.cnn_channels = [16, 32, 64, 128]
    agent_cfg.policy.cnn_output_dim = 128
    agent_cfg.policy.actor_hidden_dims = [256, 128, 64]
    agent_cfg.policy.critic_hidden_dims = [256, 128, 64]
    agent_cfg.algorithm.num_mini_batches = 16

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = args_cli.log_dir or os.path.join(log_root_path, log_dir)
    save_metadata(log_dir, args_cli, agent_cfg.seed)

    if args_cli.max_iterations:
        agent_cfg.max_iterations = args_cli.max_iterations

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    # Build the runner with the student network (uses ActorCriticAsymmetric via eval).
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.add_git_repo_to_log(__file__)


    num_critic_obs = env.num_privileged_obs
    check_checkpoint(args_cli.teacher_path, args_cli, teacher=True)
    teacher = _load_teacher(args_cli.teacher_path, num_critic_obs, env.num_actions, agent_cfg.device)

    # Rebuild alg_cfg (class_name was already popped by runner.__init__).
    alg_cfg_kwargs = dict(
        num_learning_epochs=agent_cfg.algorithm.num_learning_epochs,
        num_mini_batches=agent_cfg.algorithm.num_mini_batches,
        clip_param=agent_cfg.algorithm.clip_param,
        gamma=agent_cfg.algorithm.gamma,
        lam=agent_cfg.algorithm.lam,
        value_loss_coef=agent_cfg.algorithm.value_loss_coef,
        entropy_coef=agent_cfg.algorithm.entropy_coef,
        learning_rate=agent_cfg.algorithm.learning_rate,
        max_grad_norm=agent_cfg.algorithm.max_grad_norm,
        use_clipped_value_loss=agent_cfg.algorithm.use_clipped_value_loss,
        schedule=agent_cfg.algorithm.schedule,
        desired_kl=agent_cfg.algorithm.desired_kl,
        device=agent_cfg.device,
    )
    runner.alg = DistillPPO(
        runner.alg.actor_critic,
        teacher=teacher,
        distill_coef=args_cli.distill_coef,
        **alg_cfg_kwargs,
    )
    runner.alg.init_storage(
        env.num_envs,
        runner.num_steps_per_env,
        [env.num_obs],
        [num_critic_obs],
        [env.num_actions],
    )

    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading student checkpoint from: {resume_path}")
        check_checkpoint(resume_path, args_cli)
        runner.load(resume_path)

    env.seed(agent_cfg.seed)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    with open(os.path.join(log_dir, "losses.json"), "w") as f:
        json.dump(runner.alg.loss_history, f, indent=2)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
