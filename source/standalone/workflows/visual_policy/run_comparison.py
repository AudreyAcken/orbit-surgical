"""Run a bounded, matched teacher/student pilot and save machine-readable evaluations."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--output_dir', type=Path, required=True)
parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
parser.add_argument('--teacher_iterations', type=int, default=300)
parser.add_argument('--student_iterations', type=int, default=100)
parser.add_argument('--teacher_envs', type=int, default=128)
parser.add_argument('--student_envs', type=int, default=16)
parser.add_argument('--eval_episodes', type=int, default=50)
parser.add_argument('--camera', choices=['original', 'close', 'front'], default='original')
parser.add_argument('--max_minutes', type=float, default=75)
args = parser.parse_args()
if (args.output_dir / "pilot.json").exists():
    parser.error("Choose a fresh output_dir to preserve earlier runs.")
args.output_dir.mkdir(parents=True, exist_ok=True)
started = time.monotonic()
manifest = vars(args).copy()
manifest['output_dir'] = str(args.output_dir)
(args.output_dir/'pilot.json').write_text(json.dumps(manifest, indent=2)+'\n')
base = Path('source/standalone/workflows')


def run(script, options, log):
    remaining = args.max_minutes*60 - (time.monotonic()-started)
    if remaining <= 0:
        raise TimeoutError('Pilot time budget reached')
    command = [sys.executable, str(script), *map(str, options)]
    print('RUN', ' '.join(command), flush=True)
    with log.open('w') as output:
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True,
                       timeout=remaining, env={**os.environ, 'OMNI_KIT_ACCEPT_EULA': 'YES', 'PYTHONUNBUFFERED': '1'})


def checkpoint(directory):
    paths = list(directory.glob('model_*.pt'))
    if not paths:
        raise RuntimeError(f'No checkpoint in {directory}')
    return max(paths, key=lambda p: int(p.stem.split('_')[-1]))


for seed in args.seeds:
    for control in ['joint', 'ik']:
        prefix = args.output_dir / f'{control}_seed{seed}'
        common = ['--control', control, '--seed', seed, '--camera', args.camera]
        teacher = Path(str(prefix)+'_teacher')
        student = Path(str(prefix)+'_student')
        run(base/'rsl_rl/train.py', ['--task', 'Isaac-Lift-Needle-PSM-v0', '--headless',
            '--num_envs', args.teacher_envs, '--max_iterations', args.teacher_iterations,
            '--log_dir', teacher, *common], Path(str(prefix)+'_teacher.log'))
        for kind, folder in [('mlp', teacher), ('distill', student)]:
            if kind == 'distill':
                run(base/'visual_policy/train_distill.py', ['--num_envs', args.student_envs,
                    '--max_iterations', args.student_iterations, '--teacher_path', checkpoint(teacher),
                    '--log_dir', student, *common], Path(str(prefix)+'_student.log'))
            run(base/'visual_policy/play_policy.py', ['--model_type', kind, '--load_path', checkpoint(folder),
                '--num_envs', 10, '--num_episodes', args.eval_episodes, '--control', control,
                '--camera', args.camera, '--seed', 1000+seed, '--output', folder/'evaluation.json'],
                folder/'evaluation.log')
            result = json.loads((folder/'evaluation.json').read_text())
            if result['episodes'] != args.eval_episodes:
                raise RuntimeError(f'Incomplete evaluation in {folder}')
print('COMPARISON_COMPLETE', flush=True)
