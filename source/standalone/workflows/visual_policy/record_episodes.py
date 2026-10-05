"""Save bounded episode samples without mixing frames across simulator resets."""

import json
from pathlib import Path


def save_episode(root, episode, frames, policy_frames, distances, metrics, counts, limit, fps):
    category = ('sustained_lift' if metrics['longest_lift_streak'] >= 20
                else 'brief_lift' if metrics['lift_steps'] > 0 else 'no_lift')
    if counts[category] >= limit:
        return
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    folder = Path(root) / f'{category}_episode{episode:04d}'
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {**metrics, 'category': category, 'fps': fps,
                'sustained_20_steps': metrics['longest_lift_streak'] >= 20,
                'initial_target_distance_m': distances[0],
                'min_target_distance_m': min(distances),
                'last_observed_target_distance_m': distances[-1],
                'target_distances_m': distances,
                'frame_timing': 'Before each action; terminal post-action state excluded to avoid auto-reset frames.',
                'policy_images': 'Exact RGB input reconstructed from observation; absent for privileged MLP.'}
    with imageio.get_writer(str(folder / 'scene.mp4'), fps=fps, codec='libx264') as writer:
        for frame in frames:
            writer.append_data(frame)
    if policy_frames:
        with imageio.get_writer(str(folder / 'policy_rgb.mp4'), fps=fps, codec='libx264') as writer:
            for step, frame in enumerate(policy_frames):
                writer.append_data(frame)
                Image.fromarray(frame).save(folder / f'policy_{step:04d}.png')
    samples = policy_frames or frames
    indices = sorted(set(round(i * (len(samples)-1) / 5) for i in range(6)))
    sheet = Image.new('RGB', (256 * len(indices), 280))
    draw = ImageDraw.Draw(sheet)
    for column, step in enumerate(indices):
        sheet.paste(Image.fromarray(samples[step]).resize((256, 256)), (column*256, 24))
        draw.text((column*256+4, 4), f'Step {step}', fill='white')
    sheet.save(folder / 'contact_sheet.png')
    (folder / 'metrics.json').write_text(json.dumps(metadata, indent=2) + '\n')
    counts[category] += 1
    print(f'[INFO] Saved {category} episode: {folder}', flush=True)
