"""Metric alignment with an independently checked third observation.

All transforms map camera coordinates into the indicated world frame.
A relative transform i→j is inv(T_i) @ T_j; its translation is in camera i.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation

from .native import valid_transform


def pose_matrix(pose):
    matrix = np.eye(4)
    matrix[:3, :3] = pose.rotation.T
    matrix[:3, 3] = pose.center
    return matrix


def pose_vector(matrix):
    if matrix is None:
        return None
    return np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()].tolist()


def scaled_relative(relative, scale):
    result = relative.copy()
    result[:3, 3] *= scale
    return result


def pose_difference(first, second):
    position_error = np.linalg.norm(first[:3, 3] - second[:3, 3])
    rotation_error = Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()
    return float(position_error), float(np.degrees(rotation_error))


def mean_rotation(first, second):
    u, _, vt = np.linalg.svd(first + second)
    return u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt


@dataclass(frozen=True)
class ScaleConfig:
    min_native_baseline: float = 1e-4
    min_map_depth_fraction: float = .015
    min_direction_cosine: float = .90
    max_pair_angle_deg: float = 8.
    max_check_angle_deg: float = 12.
    max_position_depth_fraction: float = .06
    max_relative_scale_error: float = .30


@dataclass(frozen=True)
class ScaleAnchor:
    frame_id: int
    chain_id: int
    odometry: np.ndarray
    mapped: np.ndarray
    depth: float


@dataclass(frozen=True)
class ScaleEstimate:
    chain_id: int
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    diagnostics: dict


def fit_scale(previous, check, config=ScaleConfig()):
    """Fit only two previous distinct anchors and check a third held-out pose."""
    if not valid_transform(check.odometry) or not valid_transform(check.mapped):
        return None
    available = [a for a in previous
                 if a.chain_id == check.chain_id and a.frame_id != check.frame_id
                 and valid_transform(a.odometry) and valid_transform(a.mapped)]
    pairs = sorted(combinations(available, 2),
                   key=lambda p: -np.linalg.norm(p[1].mapped[:3, 3] - p[0].mapped[:3, 3]))
    for first, second in pairs:
        if first.frame_id == second.frame_id:
            continue
        depth = float(np.median([first.depth, second.depth, check.depth]))
        if not np.isfinite(depth) or depth <= 0:
            continue
        centers_odom = np.array([a.odometry[:3, 3] for a in (first, second)])
        centers_map = np.array([a.mapped[:3, 3] for a in (first, second)])
        delta_odom = centers_odom[1] - centers_odom[0]
        delta_map = centers_map[1] - centers_map[0]
        baseline_odom, baseline_map = np.linalg.norm(delta_odom), np.linalg.norm(delta_map)
        if (baseline_odom < config.min_native_baseline or
                baseline_map < config.min_map_depth_fraction * depth):
            continue
        first_rotation = first.mapped[:3, :3] @ first.odometry[:3, :3].T
        second_rotation = second.mapped[:3, :3] @ second.odometry[:3, :3].T
        pair_angle = float(np.degrees(Rotation.from_matrix(first_rotation.T @ second_rotation).magnitude()))
        if pair_angle > config.max_pair_angle_deg:
            continue
        rotation = mean_rotation(first_rotation, second_rotation)
        aligned_delta = rotation @ delta_odom
        cosine = float(aligned_delta @ delta_map / (baseline_odom * baseline_map))
        scale = float(aligned_delta @ delta_map / baseline_odom**2)
        if cosine < config.min_direction_cosine or not np.isfinite(scale) or scale <= 0:
            continue
        translation = centers_map.mean(axis=0) - scale * rotation @ centers_odom.mean(axis=0)
        pair_error = float(np.linalg.norm(scale * centers_odom @ rotation.T + translation - centers_map, axis=1).max())
        if pair_error > config.max_position_depth_fraction * depth:
            continue
        expected = np.eye(4)
        expected[:3, :3] = rotation @ check.odometry[:3, :3]
        expected[:3, 3] = scale * rotation @ check.odometry[:3, 3] + translation
        position_error, rotation_error = pose_difference(expected, check.mapped)
        if position_error > config.max_position_depth_fraction * depth or rotation_error > config.max_check_angle_deg:
            continue
        # The independent check must itself observe a resolved translation.
        resolved = 0
        consistent = True
        for anchor in (first, second):
            measured_delta = scale * rotation @ (check.odometry[:3, 3] - anchor.odometry[:3, 3])
            map_delta = check.mapped[:3, 3] - anchor.mapped[:3, 3]
            measured_length, map_length = np.linalg.norm(measured_delta), np.linalg.norm(map_delta)
            if max(measured_length, map_length) < config.min_map_depth_fraction * depth:
                continue
            if min(measured_length, map_length) < .5 * config.min_map_depth_fraction * depth:
                consistent = False
                break
            resolved += 1
            if (measured_delta @ map_delta < config.min_direction_cosine * measured_length * map_length or
                    abs(measured_length - map_length) > config.max_relative_scale_error * max(measured_length, map_length)):
                consistent = False
                break
        if not consistent or not resolved:
            continue
        diagnostics = dict(scale=scale, fit_frames=[first.frame_id, second.frame_id], held_out_frame=check.frame_id,
                           chain_id=check.chain_id, map_baseline=float(baseline_map), native_baseline=float(baseline_odom),
                           depth=depth, direction_cosine=cosine, pair_position_error=pair_error,
                           pair_angle_deg=pair_angle, check_position_error=position_error, check_angle_deg=rotation_error)
        return ScaleEstimate(check.chain_id, scale, rotation, translation, diagnostics)
    return None


def has_observable_baseline(previous, check, config=ScaleConfig()):
    """Can these distinct same-chain observations actually challenge a scale?"""
    if not valid_transform(check.odometry) or not valid_transform(check.mapped):
        return False
    available = [a for a in previous
                 if a.chain_id == check.chain_id and a.frame_id != check.frame_id
                 and valid_transform(a.odometry) and valid_transform(a.mapped)]
    for first, second in combinations(available, 2):
        if first.frame_id == second.frame_id:
            continue
        depth = float(np.median([first.depth, second.depth, check.depth]))
        if not np.isfinite(depth) or depth <= 0:
            continue
        native_baseline = np.linalg.norm(second.odometry[:3, 3] - first.odometry[:3, 3])
        map_baseline = np.linalg.norm(second.mapped[:3, 3] - first.mapped[:3, 3])
        if native_baseline >= config.min_native_baseline and map_baseline >= config.min_map_depth_fraction * depth:
            # At least one of the held-out distances must be resolved. If
            # one system disagrees with the other, this is a failed check,
            # not a reason to keep trusting the previous scale.
            for anchor in (first, second):
                native_check = np.linalg.norm(check.odometry[:3, 3] - anchor.odometry[:3, 3])
                map_check = np.linalg.norm(check.mapped[:3, 3] - anchor.mapped[:3, 3])
                if native_check >= config.min_native_baseline or map_check >= config.min_map_depth_fraction * depth:
                    return True
    return False
