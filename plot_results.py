"""Plot individual evaluation runs without pooling different experiments."""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluations', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for path in args.evaluations:
        run = json.loads(path.read_text())
        required = ('model_type', 'control', 'camera', 'seed', 'episodes',
                    'episode_returns', 'episode_lift_steps', 'episode_longest_lift_streak')
        if any(key not in run for key in required):
            parser.error(f'{path}: expected an evaluation JSON from play_policy.py')
        n = run['episodes']
        if n <= 0 or any(len(run[key]) != n for key in required[-3:]):
            parser.error(f'{path}: incomplete episode arrays')
        if any(not isinstance(x, (int, float)) or not math.isfinite(x)
               for key in required[-3:] for x in run[key]):
            parser.error(f'{path}: episode values must be finite numbers')
        runs.append(run)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [f"{p.parent.name}\n{r['model_type']} / {r['control']} / {r['camera']}\n"
              f"eval seed {r['seed']}, n={r['episodes']}" for p, r in zip(args.evaluations, runs)]
    metrics = [
        ('Ever above 2 cm (%)', [100 * sum(x > 0 for x in r['episode_lift_steps']) / r['episodes'] for r in runs]),
        ('Lift held ≥20 steps (%)', [100 * sum(x >= 20 for x in r['episode_longest_lift_streak']) / r['episodes'] for r in runs]),
        ('Mean episode return', [sum(r['episode_returns']) / r['episodes'] for r in runs]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(max(12, len(runs) * 3), 5))
    for ax, (title, values) in zip(axes, metrics):
        bars = ax.bar(range(len(runs)), values)
        ax.bar_label(bars, fmt='%.1f', padding=3)
        ax.set_xticks(range(len(runs)), labels, rotation=20, ha='right', fontsize=8)
        ax.set_title(title)
        if title.endswith('(%)'):
            ax.set_ylim(0, 110)
    fig.suptitle('Individual evaluation runs; lift metrics do not measure target completion')
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    args.output.with_suffix(args.output.suffix + '.sources.json').write_text(
        json.dumps([{'path': str(p.resolve()), 'evaluation': r} for p, r in zip(args.evaluations, runs)], indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
