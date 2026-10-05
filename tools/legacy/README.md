# Historical utilities

These one-off scripts are retained for provenance, not supported execution.
They contain old APIs, fixed paths, or assumptions about earlier image outputs.

| Script | Supported replacement |
|---|---|
| `save_depth_preview.py` | `source/standalone/workflows/visual_policy/check_images.py` for RGB checks |
| `make_figure_grid.py` | Contact sheets produced by `play_policy.py --record_episodes` |
| `compute_camera_quat.py` | `camera_pose` in `source/standalone/workflows/visual_policy/experiment.py` |

The current camera task produces RGB, not depth. The historical depth training
and visualization scripts in `visual_policy` are outside the verified workflow.
