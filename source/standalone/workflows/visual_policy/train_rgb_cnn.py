"""Train PPO with a CNN actor-critic on RGB camera observations."""

import argparse
import sys
import os

from omni.isaac.lab.app import AppLauncher

sys.path.insert(0, "source/standalone/workflows/rsl_rl")
import cli_args  # isort: skip

sys.path.insert(0, "source/standalone/workflows/visual_policy")
from experiment import add_experiment_args, configure_experiment, save_metadata, check_checkpoint

parser = argparse.ArgumentParser(description="Train needle lift with RGB CNN policy.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default="Isaac-Lift-Needle-PSM-Camera-v0")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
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
from copy import deepcopy
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner
import rsl_rl.runners.on_policy_runner as _runner_mod

from omni.isaac.lab.envs import ManagerBasedRLEnvCfg
from omni.isaac.lab.utils.io import dump_pickle, dump_yaml

import omni.isaac.lab_tasks  # noqa: F401
from omni.isaac.lab_tasks.utils import get_checkpoint_path, parse_env_cfg
from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import orbit.surgical.tasks  # noqa: F401


sys.path.insert(0, "source/standalone/workflows/visual_policy")
from networks.actor_critic_cnn import ActorCriticCNN
_runner_mod.ActorCriticCNN = ActorCriticCNN

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main():
    env_cfg: ManagerBasedRLEnvCfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    configure_experiment(env_cfg, args_cli)
    env_cfg.seed = agent_cfg.seed
    agent_cfg.device = args_cli.device
    agent_cfg.experiment_name = "needle_lift_rgb_cnn"



    agent_cfg.policy.class_name = "ActorCriticCNN"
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

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.add_git_repo_to_log(__file__)

    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        check_checkpoint(resume_path, args_cli)
        runner.load(resume_path)

    env.seed(agent_cfg.seed)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
