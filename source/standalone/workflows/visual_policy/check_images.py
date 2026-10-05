"""Inspect RGB observations and projected needle centers across seeded resets."""

import argparse
import json
from pathlib import Path

from omni.isaac.lab.app import AppLauncher
from experiment import add_experiment_args, configure_experiment

parser = argparse.ArgumentParser()
parser.add_argument('--num_envs', type=int, default=8)
parser.add_argument('--resets', type=int, default=3)
parser.add_argument('--seed', type=int, default=123)
parser.add_argument('--output_dir', type=Path, required=True)
add_experiment_args(parser)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw
from omni.isaac.lab.utils.math import subtract_frame_transforms
from omni.isaac.lab_tasks.utils import parse_env_cfg
import orbit.surgical.tasks


def main():
    cfg = parse_env_cfg('Isaac-Lift-Needle-PSM-Camera-v0', device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    robot_config = cfg.scene.robot.to_dict()
    reward_config = cfg.rewards.to_dict()
    configure_experiment(cfg, args)
    assert cfg.scene.robot.to_dict() == robot_config, "Control selection changed robot physics"
    assert cfg.rewards.to_dict() == reward_config, "Control selection changed rewards"
    env = gym.make('Isaac-Lift-Needle-PSM-Camera-v0', cfg=cfg)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tiles, crops, records = [], [], []
    try:
        for reset in range(args.resets):
            env.reset()
            for _ in range(3):
                obs, *_ = env.step(torch.zeros(env.action_space.shape, device=args.device))
            camera = env.unwrapped.scene['tiled_camera']
            rgb = camera.data.output['rgb'][..., :3]
            normalized = obs['policy'][:, -128 * 128 * 3:].reshape(-1, 128, 128, 3)
            assert torch.isfinite(obs['policy']).all(), 'Non-finite policy observation'
            assert normalized.min() >= 0 and normalized.max() <= 1, 'RGB outside [0, 1]'
            assert torch.allclose(normalized, rgb.float() / 255.0), 'Policy pixels differ from camera'
            assert (rgb.float().flatten(1).std(dim=1) > 1).all(), 'Constant or nearly blank frame'
            obj = env.unwrapped.scene['object'].data.root_pos_w
            camera_xyz, _ = subtract_frame_transforms(camera.data.pos_w, camera.data.quat_w_ros, obj)
            projected = torch.bmm(camera.data.intrinsic_matrices, camera_xyz.unsqueeze(-1)).squeeze(-1)
            uv = projected[:, :2] / projected[:, 2:]
            for i in range(args.num_envs):
                array = rgb[i].cpu().numpy().astype(np.uint8)
                frame = Image.fromarray(array)
                u, v = uv[i].tolist()
                in_frame = bool(camera_xyz[i, 2] > 0 and 0 <= u < 128 and 0 <= v < 128)
                name = f'reset{reset}_env{i}'
                frame.save(args.output_dir / f'{name}.png')
                tile = frame.resize((256, 256), Image.Resampling.NEAREST)
                draw = ImageDraw.Draw(tile)
                if in_frame:
                    draw.ellipse((u*2-5, v*2-5, u*2+5, v*2+5), outline='red', width=1)
                    x, y = int(u), int(v)
                    crop = frame.crop((x-12, y-12, x+12, y+12)).resize((128, 128), Image.Resampling.NEAREST)
                    crops.append(crop)
                draw.text((4, 4), name, fill='white')
                tiles.append(tile)
                records.append({'reset': reset, 'env': i, 'needle_center_uv': [u, v],
                                'needle_center_in_frame': in_frame, 'rgb_mean': float(array.mean()),
                                'rgb_std': float(array.std()), 'black_fraction': float((array == 0).mean()),
                                'white_fraction': float((array == 255).mean())})
        for name, images, size in [('frames', tiles, 256), ('needle_crops', crops, 128)]:
            if images:
                grid = Image.new('RGB', (size * 4, size * ((len(images)+3)//4)))
                for i, frame in enumerate(images):
                    grid.paste(frame, ((i%4)*size, (i//4)*size))
                grid.save(args.output_dir / f'{name}.png')
        report = {'camera': args.camera, 'control': args.control, 'seed': args.seed,
                  'frames': len(records), 'center_in_frame_fraction': sum(r['needle_center_in_frame'] for r in records)/len(records),
                  'note': 'Projected center tests framing, not occlusion or whole-needle visibility. Inspect crops.',
                  'samples': records}
        (args.output_dir / 'checks.json').write_text(json.dumps(report, indent=2) + '\n')
        print('IMAGE_CHECKS_PASS', args.output_dir, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    try:
        main()
    finally:
        app.close()
