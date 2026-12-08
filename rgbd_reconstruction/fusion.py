"""Fuse registered metric RGB-D observations at corrected camera poses.

Only actual sensor depth is used. Missing measurements remain holes rather
than being filled with predicted inverse depth or an estimated floor plane.
"""

from pathlib import Path
from functools import lru_cache
import time

import numpy as np


def _consistent_depth(depth, intrinsic, neighbors, *, min_views,
                      abs_tol, rel_tol):
    """Mask source measurements supported by distinct neighboring RGB-D views.

    Each neighbor is (candidate_depth, intrinsic, neighbor_w2c @ source_c2w).
    Compare projected Z to the four adjacent *measured* pixels; a neighbor
    counts once regardless of how many adjacent pixels agree.
    """
    h, w = depth.shape
    v, u = np.nonzero(depth)
    z_source = depth[v, u]
    fx, fy, cx, cy = np.asarray(intrinsic, dtype=np.float32)
    xyz = ((u.astype(np.float32) - cx) * (z_source / fx),
           (v.astype(np.float32) - cy) * (z_source / fy), z_source)
    supported = np.zeros(len(u), dtype=np.uint16)
    remaining = len(neighbors)
    for target, target_intrinsic, transform in neighbors:
        if remaining < min_views:
            # Already confirmed pixels need no more votes; pixels that cannot
            # reach the requested count need not be projected.
            active = np.flatnonzero((supported < min_views)
                                    & (supported + remaining >= min_views))
        else:
            active = np.flatnonzero(supported < min_views)
        remaining -= 1
        if not len(active):
            break
        tx, ty, tz = xyz[0][active], xyz[1][active], xyz[2][active]
        t = transform.astype(np.float32)
        x = t[0, 0]*tx + t[0, 1]*ty + t[0, 2]*tz + t[0, 3]
        y = t[1, 0]*tx + t[1, 1]*ty + t[1, 2]*tz + t[1, 3]
        z = t[2, 0]*tx + t[2, 1]*ty + t[2, 2]*tz + t[2, 3]
        infront = z > 0
        x, y, z, active = x[infront], y[infront], z[infront], active[infront]
        fx, fy, cx, cy = np.asarray(target_intrinsic, dtype=np.float32)
        px, py = x / z * fx + cx, y / z * fy + cy
        inside = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
        px, py, z, active = px[inside], py[inside], z[inside], active[inside]
        x0, y0 = np.floor(px).astype(np.intp), np.floor(py).astype(np.intp)
        x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
        tol = abs_tol + rel_tol*z
        good = np.zeros(len(x0), dtype=bool)
        for yy, xx in ((y0, x0), (y0, x1), (y1, x0), (y1, x1)):
            sample = target[yy, xx]
            good |= (sample > 0) & (np.abs(sample - z) <= tol)
        supported[active[good]] += 1
    mask = np.zeros((h, w), dtype=bool)
    mask[v, u] = supported >= min_views
    return mask


def integrate_tsdf(blob, prepared, rows, c2w, *, voxel_size=.008,
                   sdf_trunc=.03, depth_trunc=8.0, depth_sampling_stride=1,
                   temporal_filter=True, temporal_radius=3, filter_min_views=2,
                   relative_disp_cutoff=.25, consistency_abs_tol=.03,
                   consistency_rel_tol=.01):
    """Return (points, RGB colors, triangle mesh, report) in the map frame.

    The DROID intrinsics are at 1/8 scale; both the archived BGR images and
    prepared registered Z-depth arrays are at full working resolution.
    c2w is one camera-to-world rigid transform per saved DROID keyframe.
    Open3D integrates using the inverse (world-to-camera) extrinsic.
    depth_sampling_stride controls allocation of TSDF blocks, not resampling
    the RGB-D images used to update those blocks.
    The range heuristic may only reject measurements: the original viewer's
    global mean inverse-depth cutoff is used. Temporal
    consistency requires filter_min_views OTHER views within temporal_radius
    saved keyframes. It never modifies any surviving measured depth value.
    """
    import open3d as o3d

    started = time.monotonic()
    prepared = Path(prepared)
    if (not np.isfinite([voxel_size, sdf_trunc, depth_trunc]).all()
            or voxel_size <= 0 or sdf_trunc <= voxel_size or depth_trunc <= sdf_trunc):
        raise ValueError("Require 0 < voxel_size < sdf_trunc < depth_trunc")
    if depth_sampling_stride < 1 or int(depth_sampling_stride) != depth_sampling_stride:
        raise ValueError("depth_sampling_stride must be a positive integer")
    if (temporal_radius < 1 or int(temporal_radius) != temporal_radius
            or filter_min_views < 1 or int(filter_min_views) != filter_min_views
            or filter_min_views > 2*temporal_radius):
        raise ValueError("Invalid temporal_radius or filter_min_views")
    temporal_radius, filter_min_views = int(temporal_radius), int(filter_min_views)
    if (not np.isfinite([relative_disp_cutoff, consistency_abs_tol, consistency_rel_tol]).all()
            or min(relative_disp_cutoff, consistency_abs_tol, consistency_rel_tol) < 0
            or consistency_abs_tol + consistency_rel_tol == 0):
        raise ValueError("Invalid range or temporal consistency tolerance")

    images = np.asarray(blob["images"])
    stamps = np.asarray(blob["tstamps"])
    intrinsics = np.asarray(blob["intrinsics"], dtype=np.float64) * 8.0
    if images.ndim != 4 or images.shape[1] != 3 or images.dtype != np.uint8:
        raise ValueError("Expected uint8 DROID images in N x 3 x H x W layout")
    n, _, h, w = images.shape
    if min(n, h, w) == 0:
        raise ValueError("Empty reconstruction images")
    if (stamps.shape != (n,) or not np.isfinite(stamps).all()
            or not np.array_equal(stamps, np.round(stamps))
            or not (np.diff(stamps) > 0).all()
            or (stamps < 0).any() or (stamps >= len(rows)).any()):
        raise ValueError("Invalid or out-of-order keyframe indices")
    if any(row["index"] != j for j, row in enumerate(rows)):
        raise ValueError("Prepared frame indices must be consecutive from zero")
    if (intrinsics.shape != (n, 4) or not np.isfinite(intrinsics).all()
            or (intrinsics[:, :2] <= 0).any()):
        raise ValueError("Invalid DROID intrinsics")

    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.shape != (n, 4, 4) or not np.isfinite(c2w).all():
        raise ValueError("Expected finite N x 4 x 4 camera-to-world poses")
    rotations = c2w[:, :3, :3]
    if (not np.allclose(c2w[:, 3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotations), 1., atol=1e-5)):
        raise ValueError("Camera-to-world poses must be rigid SE(3) transforms")
    w2c = np.linalg.inv(c2w)
    indices = stamps.astype(np.int64).tolist()
    if relative_disp_cutoff:
        disps = np.asarray(blob["disps"])
        if disps.shape != (n, h, w) or not np.isfinite(disps).all() or (disps <= 0).any():
            raise ValueError("Expected positive finite full-resolution inverse depths for range cutoff")
        global_mean = float(disps.mean(dtype=np.float64))
        global_cutoff = 1. / (relative_disp_cutoff * global_mean)
    else:
        global_mean = None
        global_cutoff = np.inf

    @lru_cache(maxsize=2*temporal_radius+1)
    def candidate_depth(i):
        index = indices[i]
        row = rows[index]
        if not row.get("depth"):
            return None, 0, 0
        depth = np.load(prepared / row["depth"], allow_pickle=False)
        if (depth.dtype != np.float32 or depth.shape != (h, w)
                or not np.isfinite(depth).all() or (depth < 0).any()):
            raise ValueError(f"Invalid prepared metric depth for frame {index}: {row['depth']}")
        raw_count = int(np.count_nonzero(depth))
        cutoff = min(depth_trunc, global_cutoff)
        mask = (depth > 0) & (depth < cutoff)
        return np.ascontiguousarray(np.where(mask, depth, np.float32(0))), raw_count, int(mask.sum())

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_size), sdf_trunc=float(sdf_trunc),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        depth_sampling_stride=int(depth_sampling_stride))
    integrated = []
    missing = []
    empty = []
    rejected = []
    raw_pixels = 0
    candidate_pixels = 0
    valid_pixels = 0
    frame_counts = []

    for i, index in enumerate(indices):
        depth, raw_count, candidate_count = candidate_depth(i)
        raw_pixels += raw_count
        candidate_pixels += candidate_count
        frame = {"index": index, "raw_pixels": raw_count, "range_candidate_pixels": candidate_count,
                 "consistent_pixels": 0}
        frame_counts.append(frame)
        if depth is None:
            missing.append(index)
            continue
        if not raw_count:
            empty.append(index)
            continue
        if temporal_filter and candidate_count:
            neighbors = []
            # Nearest views first, then farther views in temporal window.
            for offset in range(1, temporal_radius+1):
                for j in (i-offset, i+offset):
                    if 0 <= j < n:
                        neighbor, _, neighbor_count = candidate_depth(j)
                        if neighbor_count:
                            neighbors.append((neighbor, intrinsics[j], w2c[j] @ c2w[i]))
            mask = _consistent_depth(depth, intrinsics[i], neighbors, min_views=filter_min_views,
                                     abs_tol=consistency_abs_tol, rel_tol=consistency_rel_tol)
            count = int(mask.sum())
            # Never mutate the cached candidate image: future frames compare it
            # independently, not to an already filtered version.
            depth = np.ascontiguousarray(np.where(mask, depth, np.float32(0)))
        else:
            count = candidate_count
        frame["consistent_pixels"] = count
        if not count:
            rejected.append(index)
            continue
        valid_pixels += count
        rgb = np.ascontiguousarray(images[i, ::-1].transpose(1, 2, 0))
        fx, fy, cx, cy = intrinsics[i]
        intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(depth),
            depth_scale=1., depth_trunc=float(depth_trunc), convert_rgb_to_intensity=False)
        volume.integrate(rgbd, intrinsic, w2c[i])
        integrated.append(index)

    if not integrated:
        raise ValueError("No keyframes with usable measured RGB-D depth after filtering for TSDF fusion")
    cloud = volume.extract_point_cloud()
    points = np.asarray(cloud.points, dtype=np.float32)
    colors = np.asarray(cloud.colors, dtype=np.float32)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or colors.shape != points.shape or not np.isfinite(points).all()
            or not np.isfinite(colors).all() or (colors < -1e-6).any() or (colors > 1.+1e-6).any()):
        raise ValueError("TSDF fusion produced an empty or invalid colored surface")
    # Floating point interpolation in Open3D can return 1.0000001 for a
    # saturated input channel. Bound these small numerical excursions only.
    np.clip(colors, 0., 1., out=colors)
    mesh = volume.extract_triangle_mesh()
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    mesh_colors = np.asarray(mesh.vertex_colors)
    if (not np.isfinite(vertices).all() or mesh_colors.shape != vertices.shape
            or not np.isfinite(mesh_colors).all()
            or (mesh_colors < -1e-6).any() or (mesh_colors > 1.+1e-6).any()
            or (triangles.size and (triangles.min() < 0 or triangles.max() >= len(vertices)))):
        raise ValueError("TSDF fusion produced an invalid triangle mesh")
    np.clip(mesh_colors, 0., 1., out=mesh_colors)
    if len(triangles):
        mesh.compute_vertex_normals()
    report = {
        "method": "Open3D ScalableTSDFVolume, registered measured Z-depth only",
        "units": "meters",
        "voxel_size_m": float(voxel_size),
        "sdf_trunc_m": float(sdf_trunc),
        "depth_trunc_m": float(depth_trunc),
        "depth_sampling_stride": int(depth_sampling_stride),
        "relative_disp_cutoff": float(relative_disp_cutoff),
        "global_mean_inverse_depth": global_mean,
        "global_range_cutoff_m": float(1./(relative_disp_cutoff*global_mean)) if relative_disp_cutoff else None,
        "temporal_filter": bool(temporal_filter),
        "temporal_radius": temporal_radius,
        "filter_min_other_views": filter_min_views,
        "consistency_abs_tol_m": float(consistency_abs_tol),
        "consistency_rel_tol": float(consistency_rel_tol),
        "keyframes": n,
        "integrated_keyframes": len(integrated),
        "integrated_indices": integrated,
        "missing_depth_keyframes": len(missing),
        "missing_depth_indices": missing,
        "empty_depth_keyframes": len(empty),
        "empty_depth_indices": empty,
        "rejected_depth_keyframes": len(rejected),
        "rejected_depth_indices": rejected,
        "raw_sensor_pixels": raw_pixels,
        "range_candidate_sensor_pixels": candidate_pixels,
        "consistent_sensor_pixels": valid_pixels,
        "integrated_sensor_pixels": valid_pixels,
        "frame_depth_counts": frame_counts,
        "fused_points": len(points),
        "mesh_vertices": len(vertices),
        "mesh_triangles": len(triangles),
        "bounds_min_m": points.min(axis=0).tolist(),
        "bounds_max_m": points.max(axis=0).tolist(),
        "bounds_p1_m": np.percentile(points, 1, axis=0).tolist(),
        "bounds_p99_m": np.percentile(points, 99, axis=0).tolist(),
        "elapsed_sec": time.monotonic() - started,
    }
    return points, colors, mesh, report
