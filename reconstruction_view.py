"""Shared reconstruction geometry and appearance for both map viewers.

Render stored fused geometry when present; for legacy reconstructions keep the
original CUDA reprojection and multi-view depth filter unchanged.
"""

from pathlib import Path

import numpy as np


RENDER_OPTIONS = Path(__file__).resolve().parent / "misc" / "renderoption.json"


def _build_fused_reconstruction(blob):
    """Validate and display a pre-fused map without running DROID CUDA kernels."""
    import torch
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    arrays = {}
    for key in ("fused_points", "fused_colors", "poses"):
        value = blob.get(key)
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise ValueError(f"Fused reconstruction requires floating-point tensor {key}")
        arrays[key] = value.detach().to(dtype=torch.float64, device="cpu").numpy()
    points, colors, poses = (arrays[k] for k in ("fused_points", "fused_colors", "poses"))
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) == 0
            or colors.shape != points.shape or not np.isfinite(points).all()
            or not np.isfinite(colors).all() or (colors < 0).any() or (colors > 1).any()):
        raise ValueError("Invalid fused geometry: expected nonempty finite N x 3 points and RGB colors in [0,1]")
    if (poses.ndim != 2 or poses.shape[1] != 7 or len(poses) == 0 or not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-3)):
        raise ValueError("Invalid corrected poses: expected N x 7 world-to-camera xyzw")

    def valid_metadata(value):
        if isinstance(value, dict):
            return all(isinstance(k, str) and valid_metadata(v) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return all(valid_metadata(v) for v in value)
        if isinstance(value, float):
            return np.isfinite(value)
        return value is None or isinstance(value, (int, bool, str))

    if "fusion_metadata" in blob:
        metadata = blob["fusion_metadata"]
        if not isinstance(metadata, dict) or not valid_metadata(metadata):
            raise ValueError("Invalid fusion_metadata: expected a dictionary of finite scalars/lists/dictionaries")

    matrices = np.tile(np.eye(4), (len(poses), 1, 1))
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix().transpose(0, 2, 1)
    matrices[:, :3, :3] = rotations
    matrices[:, :3, 3] = -(rotations @ poses[:, :3, None])[:, :, 0]
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud, matrices


def build_reconstruction(filename, filter_threshold=.005, filter_count=3, stride=2):
    """Return the colored map cloud and camera-to-world pose matrices.

    Fused maps are displayed directly on CPU, with no multi-view filtering.
    Legacy maps retain the original CUDA visualization path.
    """
    import torch

    if stride < 1 or int(stride) != stride:
        raise ValueError("Cloud stride must be a positive integer")
    if not np.isfinite(filter_threshold) or filter_threshold <= 0:
        raise ValueError("Depth filter threshold must be finite and positive")
    if filter_count < 1 or int(filter_count) != filter_count:
        raise ValueError("Depth filter count must be a positive integer")
    blob = torch.load(filename, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict):
        raise ValueError("Expected a reconstruction dictionary")
    if "fused_points" in blob or "fused_colors" in blob or "fusion_metadata" in blob:
        return _build_fused_reconstruction(blob)

    if not torch.cuda.is_available():
        raise RuntimeError("Map rendering requires CUDA, like view_reconstruction.py; localize.py runs on CPU")

    import droid_backends
    import open3d as o3d
    from lietorch import SE3

    images = blob["images"].cuda()[..., ::stride, ::stride]
    disps = blob["disps"].cuda()[..., ::stride, ::stride].contiguous()
    poses = blob["poses"].cuda()
    intrinsics = (8.0 / stride) * blob["intrinsics"].cuda()

    index = torch.arange(len(images), device="cuda")
    threshold = filter_threshold * torch.ones_like(disps.mean(dim=[1, 2]))
    with torch.no_grad():
        camera_poses = SE3(poses).inv()
        points = droid_backends.iproj(camera_poses.data, disps, intrinsics[0])
        counts = droid_backends.depth_filter(poses, disps, intrinsics[0], index, threshold)
        mask = (counts >= filter_count) & (disps > .25 * disps.mean())
        colors = images[:, [2, 1, 0]].permute(0, 2, 3, 1) / 255.0
        points_np = points[mask].cpu().numpy()
        colors_np = colors[mask].cpu().numpy()
        pose_matrices = camera_poses.matrix().cpu().numpy()
    if not len(points_np):
        raise ValueError("No map points pass the multi-view filter; check --filter-count/--filter-threshold")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points_np)
    cloud.colors = o3d.utility.Vector3dVector(colors_np)
    return cloud, pose_matrices


def configure_rendering(visualizer):
    if not RENDER_OPTIONS.is_file():
        raise FileNotFoundError(RENDER_OPTIONS)
    # Open3D returns None on success, not a boolean.
    visualizer.get_render_option().load_from_json(str(RENDER_OPTIONS))


def create_camera_actor(pose=None, scale=.05, color=(0., .5, .9)):
    """Same frustum geometry as the original reconstruction viewer."""
    import open3d as o3d

    points = np.array([[0, 0, 0], [-1, -1, 1.5], [1, -1, 1.5], [1, 1, 1.5],
                       [-1, 1, 1.5], [-.5, 1, 1.5], [.5, 1, 1.5], [0, 1.2, 1.5]])
    lines = np.array([[1, 2], [2, 3], [3, 4], [4, 1], [1, 0], [0, 2],
                      [3, 0], [0, 4], [5, 7], [7, 6]])
    actor = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(points * scale),
                                lines=o3d.utility.Vector2iVector(lines))
    actor.paint_uniform_color(color)
    if pose is not None:
        actor.transform(pose)
    return actor
