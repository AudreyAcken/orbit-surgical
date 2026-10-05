"""
Creates two figures from saved eval images:
  1. camera_samples.png  - 2-row grid: lifted vs not-lifted frames
  2. failure_cases.png   - 3 sequential frames from a failing episode
"""

import os
import glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMG_DIR = "sample_images"
OUT_DIR = "paper/figures"
os.makedirs(OUT_DIR, exist_ok=True)

all_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
lifted = [f for f in all_files if "LIFTED" in f]
down   = [f for f in all_files if "_down" in f]

print(f"Found {len(lifted)} lifted frames, {len(down)} down frames")


def make_grid(image_paths, ncols, title_label=None):
    imgs = [Image.open(p).resize((128, 128)) for p in image_paths]
    nrows = (len(imgs) + ncols - 1) // ncols
    pad = 4
    label_h = 20 if title_label else 0
    W = ncols * (128 + pad) + pad
    H = nrows * (128 + pad) + pad + label_h
    canvas = Image.new("RGB", (W, H), (240, 240, 240))
    for i, img in enumerate(imgs):
        r, c = divmod(i, ncols)
        x = pad + c * (128 + pad)
        y = pad + label_h + r * (128 + pad)
        canvas.paste(img, (x, y))
    if title_label:
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 4), title_label, fill=(50, 50, 50))
    return canvas


# --- Figure 1: camera_samples (lifted row + down row) ---
n = min(4, len(lifted), len(down))
if n > 0:
    row_lifted = make_grid(lifted[:n], ncols=n, title_label="Needle lifted (success)")
    row_down   = make_grid(down[:n],   ncols=n, title_label="Needle not lifted (failure)")
    combined = Image.new("RGB", (row_lifted.width, row_lifted.height + row_down.height + 4), (200, 200, 200))
    combined.paste(row_lifted, (0, 0))
    combined.paste(row_down, (0, row_lifted.height + 4))
    combined.save(os.path.join(OUT_DIR, "camera_samples.png"), dpi=(150, 150))
    print("Saved camera_samples.png")
else:
    print("Not enough images for camera_samples — need both lifted and down frames")


# --- Figure 2: failure_cases (3 sequential down frames) ---
if len(down) >= 3:
    # Pick 3 evenly spaced down frames
    indices = [0, len(down)//2, len(down)-1]
    frames = [down[i] for i in indices]
    labels = ["(a) Approaching needle", "(b) Grasp attempt", "(c) Episode end — not lifted"]
    pad = 6
    label_h = 22
    W = 3 * (128 + pad) + pad
    H = 128 + pad * 2 + label_h
    canvas = Image.new("RGB", (W, H), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)
    for i, (path, label) in enumerate(zip(frames, labels)):
        img = Image.open(path).resize((128, 128))
        x = pad + i * (128 + pad)
        canvas.paste(img, (x, pad))
        draw.text((x, pad + 128 + 4), label, fill=(50, 50, 50))
    canvas.save(os.path.join(OUT_DIR, "failure_cases.png"), dpi=(150, 150))
    print("Saved failure_cases.png")
else:
    print("Need at least 3 down frames for failure_cases")
