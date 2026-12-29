"""Geometry and immutable motion-only optimisation for fixed RGB-D references."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def pose_vector(pose):
    return np.r_[pose.tvec.reshape(3), Rotation.from_matrix(pose.rotation).as_quat()].astype(np.float32)


def camera_center(vector):
    return -Rotation.from_quat(vector[3:]).inv().apply(vector[:3])


def coarse_disparity(full):
    """The feature-grid ray (u,v) corresponds to full pixel (8u,8v)."""
    sampled = np.asarray(full[::8, ::8], dtype=np.float32)
    valid = np.isfinite(sampled) & (sampled > 0)
    if np.any(valid):
        median = np.median(sampled[valid])
        valid &= (sampled >= .03 * median) & (sampled <= 30. * median)
    # Finite placeholder for iproj on masked-out rays.
    return np.where(valid, sampled, 1.).astype(np.float32), valid


def project_world(world, vector, intrinsics):
    camera = Rotation.from_quat(vector[3:]).apply(world.reshape(-1, 3)).reshape(world.shape) + vector[:3]
    depth = camera[..., 2]
    safe = np.where(depth > 1e-8, depth, 1.)
    coordinates = camera[..., :2] / safe[..., None] * intrinsics[:2] + intrinsics[2:]
    return coordinates, depth


def visible_projection(poses, disps, intrinsics, ii, jj, source_valid):
    """Return current feature-grid projections and z-buffered visible rays.

    Occlusion is tested per destination over all map sources (including the
    temporary projected depth source for a temporal edge).
    """
    from lietorch import SE3
    from geom.projective_ops import projective_transform
    projected, positive = projective_transform(SE3(poses), disps, intrinsics, ii, jj, return_depth=True)
    coords, inverse_depth = projected[..., :2], projected[..., 2]
    h, w = disps.shape[-2:]
    valid = (positive[..., 0].bool() & source_valid[:, ii] & torch.isfinite(projected).all(dim=-1)
             & (inverse_depth > 0) & (coords[..., 0] >= 0) & (coords[..., 0] <= w-1)
             & (coords[..., 1] >= 0) & (coords[..., 1] <= h-1))
    safe = torch.nan_to_num(coords, nan=0., posinf=0., neginf=0.)
    cells = (safe[..., 1].round().long().clamp(0, h-1) * w + safe[..., 0].round().long().clamp(0, w-1))
    for destination in torch.unique(jj):
        edge = jj == destination
        indices = cells[:, edge].reshape(poses.shape[0], -1)
        depths = torch.where(valid[:, edge], inverse_depth[:, edge], 0.).reshape(poses.shape[0], -1)
        buffer = torch.zeros((poses.shape[0], h*w), device=poses.device, dtype=poses.dtype)
        buffer.scatter_reduce_(1, indices, depths, reduce='amax', include_self=True)
        nearest = buffer.gather(1, indices).reshape_as(inverse_depth[:, edge])
        valid[:, edge] &= inverse_depth[:, edge] >= .8 * nearest
    return safe, valid, inverse_depth, cells


def projected_depth(poses, disps, intrinsics, map_count, source_valid, query_index):
    """Project fixed map depth into a temporary query z-buffer, retaining holes."""
    device = poses.device
    ii = torch.arange(map_count, device=device)
    jj = torch.full_like(ii, query_index)
    _, visible, inverse_depth, cells = visible_projection(poses, disps, intrinsics, ii, jj, source_valid)
    h, w = disps.shape[-2:]
    buffer = torch.zeros((1, h*w), device=device, dtype=disps.dtype)
    buffer.scatter_reduce_(1, cells.reshape(1, -1), torch.where(visible, inverse_depth, 0.).reshape(1, -1),
                           reduce='amax', include_self=True)
    buffer = buffer.reshape(1, h, w)
    valid = buffer > 0
    return torch.where(valid, buffer, 1.), valid


def motion_only(target, weight, poses, disps, intrinsics, ii, jj, fixedp, steps=1):
    """Return updated query poses only; fixed prefix and depths are never written."""
    from lietorch import SE3
    from geom.ba import MoBA
    working = poses.clone()
    for _ in range(steps):
        result = MoBA(target, weight, None, SE3(working), disps, intrinsics, ii, jj, fixedp=fixedp, rig=1)
        working = torch.cat((poses[:, :fixedp], result.data[:, fixedp:]), dim=1)
    return working
