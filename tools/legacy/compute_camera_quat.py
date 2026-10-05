"""Compute camera quaternion for a given eye/lookat in Isaac Lab world convention."""
import numpy as np

def lookat_to_quat_world(eye, target, world_up=np.array([0., 0., 1.])):
    """
    World convention: camera forward=+X, up=+Z.
    Returns quaternion (w, x, y, z).
    """
    # Camera +X axis = forward direction
    cam_x = np.array(target) - np.array(eye)
    cam_x = cam_x / np.linalg.norm(cam_x)

    # Camera +Y axis = right = world_up × forward (right-hand rule: X=fwd, Y=right, Z=up)
    cam_y = np.cross(world_up, cam_x)
    cam_y = cam_y / np.linalg.norm(cam_y)

    # Camera +Z axis = up = complete right-hand frame
    cam_z = np.cross(cam_x, cam_y)  # will point approximately toward world up
    cam_z = cam_z / np.linalg.norm(cam_z)

    # Rotation matrix (columns = camera axes in world frame)
    R = np.column_stack([cam_x, cam_y, cam_z])

    # Matrix to quaternion (Shepperd method)
    trace = R[0,0] + R[1,1] + R[2,2]
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        w = 0.25 * s
        x = (R[2,1] - R[1,2]) / s
        y = (R[0,2] - R[2,0]) / s
        z = (R[1,0] - R[0,1]) / s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2 * np.sqrt(1 + R[0,0] - R[1,1] - R[2,2])
        w = (R[2,1] - R[1,2]) / s
        x = 0.25 * s
        y = (R[0,1] + R[1,0]) / s
        z = (R[0,2] + R[2,0]) / s
    elif R[1,1] > R[2,2]:
        s = 2 * np.sqrt(1 + R[1,1] - R[0,0] - R[2,2])
        w = (R[0,2] - R[2,0]) / s
        x = (R[0,1] + R[1,0]) / s
        y = 0.25 * s
        z = (R[1,2] + R[2,1]) / s
    else:
        s = 2 * np.sqrt(1 + R[2,2] - R[0,0] - R[1,1])
        w = (R[1,0] - R[0,1]) / s
        x = (R[0,2] + R[2,0]) / s
        y = (R[1,2] + R[2,1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z])
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q


# Camera positions to try
cameras = {
    "steep_angle": {"eye": [0.15, 0.15, 0.35], "target": [0.0, 0.0, 0.0]},
    "front_steep": {"eye": [0.25, 0.0, 0.3], "target": [0.0, 0.0, 0.0]},
    "top_down": {"eye": [0.0, 0.0, 0.4], "target": [0.0, 0.0, 0.0]},
}

for name, cfg in cameras.items():
    q = lookat_to_quat_world(cfg["eye"], cfg["target"])
    print(f"\n{name}:")
    print(f"  pos = {cfg['eye']}")
    print(f"  rot = ({q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}, {q[3]:.4f})")
