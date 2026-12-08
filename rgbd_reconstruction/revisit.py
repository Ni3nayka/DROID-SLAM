"""Conservative offline RGB-D revisit measurements.

Descriptor retrieval proposes pairs; measured registered depths and independently
matched image features determine the SE(3) observation. No pose prior or DROID
predicted depth is ever emitted as a measurement.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse


def _fit_rigid(source, target):
    source_center, target_center = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = target_center - rotation @ source_center
    return transform


def _apply(transform, points):
    return points @ transform[:3, :3].T + transform[:3, 3]


def estimate_rigid_ransac(source, target, *, threshold=.055, seed=0, trials=800):
    """Fit source-to-target 3-D correspondences with outlier rejection.

    Returns (matrix, inlier mask) or (None, all-false mask). Assumes measurements
    in metres. No scale degree of freedom, reflections, or pose prior.
    """
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if source.ndim != 2 or source.shape != target.shape or source.shape[1] != 3:
        raise ValueError("source and target must be matching Nx3 arrays")
    if not np.isfinite(threshold) or threshold <= 0 or trials < 1:
        raise ValueError("Positive RANSAC threshold and trial count required")
    valid = np.isfinite(source).all(1) & np.isfinite(target).all(1)
    indices = np.flatnonzero(valid)
    best = np.zeros(len(source), dtype=bool)
    if len(indices) < 3:
        return None, best
    rng = np.random.default_rng(seed)
    best_residual = np.inf
    for _ in range(trials):
        sample = rng.choice(indices, 3, replace=False)
        a, b = source[sample], target[sample]
        if min(np.linalg.norm(np.cross(a[1]-a[0], a[2]-a[0])),
               np.linalg.norm(np.cross(b[1]-b[0], b[2]-b[0]))) < .001:
            continue
        transform = _fit_rigid(a, b)
        residual = np.linalg.norm(_apply(transform, source) - target, axis=1)
        inliers = valid & (residual <= threshold)
        n = inliers.sum()
        if n < 3 or n < best.sum():
            continue
        med = np.median(residual[inliers])
        if n > best.sum() or med < best_residual:
            best, best_residual = inliers, med
            if n == len(indices):
                break
    if best.sum() < 3:
        return None, best
    for _ in range(4):
        transform = _fit_rigid(source[best], target[best])
        inliers = valid & (np.linalg.norm(_apply(transform, source) - target, axis=1) <= threshold)
        if inliers.sum() < 3:
            break
        if np.array_equal(inliers, best):
            break
        best = inliers
    return _fit_rigid(source[best], target[best]), best


def _sample_points(depth, uv, intrinsics):
    """Backproject feature coordinates using local measured depth only.

    A median of a small neighbourhood tolerates scattered registration holes.
    Reject discontinuities rather than assigning the foreground/background depth
    arbitrarily. Invalid samples remain NaN.
    """
    depth, uv = np.asarray(depth), np.asarray(uv, dtype=float)
    h, w = depth.shape
    fx, fy, cx, cy = intrinsics[:4]
    points = np.full((len(uv), 3), np.nan)
    for k, (u, v) in enumerate(uv):
        x, y = int(round(u)), int(round(v))
        if not (2 <= x < w-2 and 2 <= y < h-2):
            continue
        patch = depth[y-2:y+3, x-2:x+3]
        positive = patch[np.isfinite(patch) & (patch >= .3) & (patch <= 8.)]
        if len(positive) < 5:
            continue
        z = float(np.median(positive))
        if np.percentile(positive, 90) - np.percentile(positive, 10) > .045 + .018*z:
            continue
        # A hole is interpolated only from a locally consistent patch.
        points[k] = ((u-cx)*z/fx, (v-cy)*z/fy, z)
    return points


def _spread(points, uv, shape):
    h, w = shape
    centered = points - points.mean(0)
    spread = np.linalg.svd(centered / np.sqrt(len(points)), compute_uv=False)
    uv_extent = np.ptp(uv, axis=0) / [w, h]
    cell = np.floor(uv / [w/4, h/4]).astype(int)
    cells = len(np.unique(np.clip(cell, 0, 3), axis=0))
    return spread, uv_extent, cells


def _depth_agreement(source, target, k_source, k_target, transform, *, visibility_aware=False):
    """Evaluate held-out depth reprojection on a sparse regular grid.

    Missing depth is excluded. For partial-overlap textured plane verification
    we also exclude points demonstrably behind a measured target surface.
    Front-surface disagreement always counts against the score. 
    """
    h, w = source.shape
    v, u = np.meshgrid(np.arange(3, h-3, 6), np.arange(3, w-3, 6), indexing="ij")
    z = source[v, u]
    valid = np.isfinite(z) & (z >= .3) & (z <= 8.)
    u, v, z = u[valid], v[valid], z[valid]
    fx, fy, cx, cy = k_source[:4]
    p = np.column_stack([(u-cx)*z/fx, (v-cy)*z/fy, z])
    q = _apply(transform, p)
    fx, fy, cx, cy = k_target[:4]
    positive = q[:, 2] > .2
    q = q[positive]
    if not len(q):
        return {"projected": 0, "valid_projected": 0, "occluded": 0, "comparable": 0,
                "comparable_fraction": 0., "consistent": 0, "fraction": 0.}
    x = np.round(fx*q[:, 0]/q[:, 2]+cx).astype(int)
    y = np.round(fy*q[:, 1]/q[:, 2]+cy).astype(int)
    ht, wt = target.shape
    inside = (x >= 1) & (x < wt-1) & (y >= 1) & (y < ht-1)
    x, y, q = x[inside], y[inside], q[inside]
    measured = target[y, x]
    measured_valid = np.isfinite(measured) & (measured >= .3) & (measured <= 8.)
    dz = np.abs(measured-q[:, 2])
    tolerance = .055 + .022*q[:, 2]
    agree = measured_valid & (dz <= tolerance)
    occluded = measured_valid & (q[:, 2] > measured + tolerance)
    comparable = measured_valid & ~occluded if visibility_aware else measured_valid
    return {"projected": int(len(q)), "valid_projected": int(measured_valid.sum()),
            "occluded": int(occluded.sum()), "comparable": int(comparable.sum()),
            "comparable_fraction": float(comparable.sum()/max(1, measured_valid.sum())),
            "consistent": int(agree.sum()), "fraction": float(agree.sum()/max(1, comparable.sum()))}


def _rotation_angle_deg(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)*.5, -1, 1))))


def _plane_holdout(source, target, uv, shape, *, seed):
    """Block-heldout metric registration check for textured planar hypotheses.

    The training transform is estimated without any correspondences from
    held-out source image cells, then independently tested on those matches.
    """
    h, w = shape
    cells = np.clip(np.floor(uv / [w/8, h/8]).astype(int), 0, 7)
    ids = cells[:, 0] + 8*cells[:, 1]
    unique = np.unique(ids)
    # Predetermined split from source coordinates/counts only. Select a
    # balanced pair of spatially separated blocks without using any residual,
    # inlier mask or target location; sparse edge cells alone would not be
    # a meaningful validation sample.
    counts = {cell: int(np.sum(ids == cell)) for cell in unique}
    choices = [(a, b) for a, b in combinations(unique, 2)
               if 8 <= counts[a] + counts[b] <= len(ids)-25]
    if not choices:
        return False, {"holdout_cells": 0, "holdout_matches": 0, "training_matches": len(ids)}
    hold_ids = min(choices, key=lambda pair: (
        abs(counts[pair[0]] + counts[pair[1]] - .25*len(ids)),
        -((pair[0]%8-pair[1]%8)**2+(pair[0]//8-pair[1]//8)**2),
        pair))
    held = np.isin(ids, hold_ids)
    stats = {"holdout_cells": int(len(hold_ids)), "holdout_matches": int(held.sum()),
             "training_matches": int((~held).sum())}
    if held.sum() < 8 or (~held).sum() < 25:
        return False, stats
    train_matrix, train_inliers = estimate_rigid_ransac(source[~held], target[~held],
                                                       threshold=.04, seed=seed+1)
    if train_matrix is None or train_inliers.sum() < 20 or train_inliers.mean() < .75:
        return False, stats
    residual = np.linalg.norm(_apply(train_matrix, source[held])-target[held], axis=1)
    count = int(np.sum(residual <= .035))
    stats.update(holdout_inliers=count, holdout_inlier_fraction=count/len(residual),
                 holdout_median_residual_m=float(np.median(residual)))
    return count >= 8 and count/len(residual) >= .75 and np.median(residual) <= .02, stats


def _verify(source, target, uv_source, uv_target, depth_source, depth_target,
            k_source, k_target, prior, *, seed, gravity_source=None, gravity_target=None):
    """Verify matched 3-D points and independent depth geometry.

    Non-collinear uniquely matched textured points on a wall constrain a
    full rigid transform, unlike untextured point-to-plane ICP. Permit a
    stricter separate wall-plane branch, while rejecting floor-like normals,
    line-like support and ambiguous repeated facade hypotheses.
    """
    stats = {"raw_depth_correspondences": int(len(source))}
    if len(source) < 25:
        return None, "insufficient_raw_depth_matches", stats
    matrix, inliers = estimate_rigid_ransac(source, target, seed=seed)
    count = int(inliers.sum())
    stats.update(inliers=count, inlier_fraction=count/len(source))
    if matrix is None or count < 22 or count/len(source) < .55:
        return None, "insufficient_rigid_consensus", stats
    residual = np.linalg.norm(_apply(matrix, source[inliers])-target[inliers], axis=1)
    stats.update(median_residual_m=float(np.median(residual)),
                 rmse_m=float(np.sqrt(np.mean(residual**2))))
    if stats["median_residual_m"] > .032 or stats["rmse_m"] > .040:
        return None, "high_metric_residual", stats
    geometries = []
    planar = False
    for label, pts, uv, depth, gravity in (
            ("source", source, uv_source, depth_source, gravity_source),
            ("target", target, uv_target, depth_target, gravity_target)):
        spread, extent, cells = _spread(pts[inliers], uv[inliers], depth.shape)
        stats[label + "_spread_m"] = spread.tolist()
        stats[label + "_image_extent_fraction"] = extent.tolist()
        stats[label + "_occupied_cells"] = cells
        if spread[1] < .10 or spread[1] / max(spread[0], 1e-9) < .18:
            return None, "degenerate_line_geometry", stats
        planar = planar or spread[2] < .025 or spread[2] / spread[0] < .035
        geometries.append((label, pts[inliers], uv[inliers], depth.shape, gravity,
                           spread, extent, cells))
    delta = np.linalg.inv(prior) @ matrix
    stats["prior_translation_disagreement_m"] = float(np.linalg.norm(delta[:3, 3]))
    stats["prior_rotation_disagreement_deg"] = _rotation_angle_deg(delta[:3, :3])
    stats["verification_branch"] = "textured_wall_plane" if planar else "nonplanar"
    if planar:
        if (count < 35 or count/len(source) < .75 or stats["median_residual_m"] > .015 or
                stats["rmse_m"] > .025):
            return None, "insufficient_planar_consensus", stats
        if stats["prior_translation_disagreement_m"] > .25 or stats["prior_rotation_disagreement_deg"] > 3.:
            return None, "planar_pose_prior_disagreement", stats
        for label, pts, uv, shape, gravity, spread, extent, _ in geometries:
            _, _, vt = np.linalg.svd(pts-pts.mean(0), full_matrices=False)
            gravity = np.array([0., 1., 0.]) if gravity is None else np.asarray(gravity)
            alignment = float(abs(vt[-1] @ gravity / np.linalg.norm(gravity)))
            h, w = shape
            normalized_uv = uv / [w, h]
            hull_area = float(cv2.contourArea(cv2.convexHull(normalized_uv.astype(np.float32))))
            cells8 = len(np.unique(np.floor(normalized_uv*8).astype(int), axis=0))
            stats[label + "_plane_gravity_alignment"] = alignment
            stats[label + "_image_hull_fraction"] = hull_area
            stats[label + "_occupied_cells_8"] = cells8
            if alignment > .8:
                return None, "floor_like_planar_geometry", stats
            # Finer support grid for narrow but genuinely two-dimensional
            # textured facades; actual hull area and physical spread both
            # constrain the fit (a long wallpaper strip does not suffice).
            if (spread[1]/spread[0] < .35 or min(extent) < .15 or
                    hull_area < .035 or cells8 < 6):
                return None, "narrow_planar_support", stats
        heldout_ok, heldout = _plane_holdout(source, target, uv_source, depth_source.shape, seed=seed)
        stats["planar_heldout"] = heldout
        if not heldout_ok:
            return None, "planar_heldout_disagreement", stats
    else:
        for _, _, _, _, _, _, extent, cells in geometries:
            if min(extent) < .20 or cells < 5:
                return None, "narrow_image_support", stats
        if stats["prior_translation_disagreement_m"] > 1 or stats["prior_rotation_disagreement_deg"] > 20.:
            return None, "pose_prior_disagreement", stats
    for label, da, db, ka, kb, t in (
        ("forward", depth_source, depth_target, k_source, k_target, matrix),
        ("backward", depth_target, depth_source, k_target, k_source, np.linalg.inv(matrix))):
        agreement = _depth_agreement(da, db, ka, kb, t, visibility_aware=planar)
        stats[label + "_depth_agreement"] = agreement
        if (agreement["comparable"] < 80 or agreement["consistent"] < (100 if planar else 55)
                or agreement["fraction"] < (.75 if planar else .65)
                or (planar and agreement["comparable_fraction"] < .35)):
            return None, "independent_depth_disagreement", stats
    return matrix, "accepted", stats



def _features(image, detector, *, binary=True):
    grey = cv2.cvtColor(np.moveaxis(image, 0, -1), cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(grey, None)
    if descriptors is None:
        return np.empty((0, 2)), np.empty((0, 32 if binary else 128), np.uint8 if binary else np.float32)
    return np.asarray([kp.pt for kp in keypoints]), descriptors


def _similarity(features, seed, *, hash_bits=16, hash_count=8):
    """Cheap appearance retrieval by IDF-weighted binary descriptor hashes.

    Independent of poses; multiple hash projections reduce single-word
    collision bias. Used for ranking only, never as geometric evidence.
    """
    rng = np.random.default_rng(seed)
    projections = rng.choice(256, size=hash_bits*hash_count, replace=False).reshape(hash_count, hash_bits)
    words_per_projection = 1 << hash_bits
    offsets = words_per_projection*np.arange(len(projections))
    r, c, v = [], [], []
    for i, (_, desc) in enumerate(features):
        if len(desc) == 0:
            continue
        bits = np.unpackbits(desc, axis=1)
        words = (bits[:, projections] * (1 << np.arange(hash_bits))).sum(2) + offsets
        ids, counts = np.unique(words, return_counts=True)
        r.append(np.full(len(ids), i, dtype=np.int32)); c.append(ids.astype(np.int32)); v.append(np.sqrt(counts).astype(np.float32))
    if not r:
        return np.zeros((len(features), len(features)), dtype=np.float32)
    hist = sparse.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
                             shape=(len(features), hash_count*words_per_projection), dtype=np.float32)
    df = np.asarray((hist != 0).sum(axis=0)).ravel()
    hist = hist.multiply(np.log((len(features)+1)/(df+1)) + .2).tocsr()
    norms = np.sqrt(np.asarray(hist.multiply(hist).sum(axis=1)).ravel())
    normal = sparse.diags(1/np.maximum(norms, 1e-9)) @ hist
    return (normal @ normal.T).toarray()


def _mutual_matches(descriptors_a, descriptors_b, *, binary=True):
    if min(len(descriptors_a), len(descriptors_b)) < 2:
        return np.empty((0, 2), dtype=int)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING if binary else cv2.NORM_L2)
    def select(a, b):
        return {m.queryIdx: m.trainIdx for candidates in matcher.knnMatch(a, b, k=2)
                if len(candidates) == 2 for m, n in [candidates]
                if m.distance < (.8 if binary else .78)*n.distance and (not binary or m.distance <= 60)}
    ab, ba = select(descriptors_a, descriptors_b), select(descriptors_b, descriptors_a)
    return np.asarray([(i, j) for i, j in ab.items() if ba.get(j) == i], dtype=int).reshape(-1, 2)


def _round_robin(lists):
    """Interleave candidate channels while removing duplicate pairs."""
    ranked, seen = [], set()
    for k in range(max(map(len, lists), default=0)):
        for sequence in lists:
            if k < len(sequence) and sequence[k] not in seen:
                ranked.append(sequence[k])
                seen.add(sequence[k])
    return ranked


def find_revisit_edges(blob, prepared: Path, rows: list, c2w: np.ndarray, *,
                       min_time_separation=10., max_candidates=220, max_edges=24, seed=0):
    """Find conservative nonadjacent RGB-D loop observations.

    Returns edges with i,j keyframe slots (not selected-frame indices), a metric
    transform from camera i to camera j, uncertainty scales, scalar confidence
    and a verification statistics dictionary; report is JSON serializable. Missing depth is not imputed from
    DROID. Pose consistency rejects grossly contradictory loops, but the
    initial poses never enter the fit itself.
    """
    if min_time_separation <= 0 or max_candidates < 1 or max_edges < 1:
        raise ValueError("Positive candidate, edge and separation limits required")
    c2w = np.asarray(c2w, dtype=float)
    frames = np.asarray(blob["tstamps"])
    if not np.isfinite(frames).all() or not np.equal(frames, frames.astype(int)).all():
        raise ValueError("Expected selected-frame integer indices")
    frames = frames.astype(int)
    n = len(frames)
    if not n:
        raise ValueError("Empty keyframe map")
    images, intrinsics = np.asarray(blob["images"]), np.asarray(blob["intrinsics"])
    if (np.any(frames < 0) or np.any(frames >= len(rows)) or
            images.shape[:2] != (n, 3) or c2w.shape != (n, 4, 4) or
            intrinsics.shape[0] != n or intrinsics.shape[1] < 4 or
            not np.isfinite(c2w).all() or not np.isfinite(intrinsics).all() or
            np.any(intrinsics[:, :2] <= 0)):
        raise ValueError("Invalid keyframe inputs")
    # Serialized DROID intrinsics are at the 1/8 feature-grid resolution.
    # Saved RGB and registered depths are full-resolution.
    intrinsics = intrinsics[:, :4].astype(float) * 8.
    prepared = Path(prepared)
    selected = [rows[index] for index in frames]
    seconds = np.asarray([(row["timestamp_ns"] - selected[0]["timestamp_ns"])/1e9
                          for row in selected])
    if not np.all(np.diff(seconds) > 0):
        raise ValueError("Expected strictly increasing keyframe times")
    available = [bool(row.get("depth")) and (prepared / row["depth"]).is_file()
                 for row in selected]
    report = {"keyframes": n, "raw_depth_keyframes": sum(available),
              "min_time_separation_s": min_time_separation, "max_candidates": max_candidates,
              "max_edges": max_edges, "descriptor": "ORB IDF hash retrieval + ORB/SIFT mutual ratio verification",
              "depth_source": "registered metric raw .npy only", "attempts": []}
    orb = cv2.ORB_create(nfeatures=1200, fastThreshold=12)
    features = [_features(image, orb) if available[i] else
                (np.empty((0, 2)), np.empty((0, 32), np.uint8)) for i, image in enumerate(images)]
    appearance = _similarity(features, seed)
    distance = np.linalg.norm(c2w[:, None, :3, 3] - c2w[None, :, :3, 3], axis=2)
    direction = np.clip(c2w[:, :3, 2] @ c2w[:, :3, 2].T, -1, 1)
    eligible = ((seconds[None, :] - seconds[:, None] >= min_time_separation) &
                np.asarray(available)[:, None] & np.asarray(available)[None, :] &
                (appearance > 0))
    # Pose-independent appearance and pose-proposed overlap candidates.
    # Reserve candidate capacity for both channels *and* for true temporal
    # revisits (>=30s). Otherwise the numerous 10-15s adjacent stretches
    # consume the entire budget.
    overlap = np.exp(-distance**2/(2*1.2**2)) * np.maximum(direction, 0)
    long_mask = seconds[None, :] - seconds[:, None] >= max(30., min_time_separation)
    def rank_group(group):
        appearance_pairs, spatial_pairs = {}, {}
        for i in range(n):
            js = np.flatnonzero(group[i])
            if not len(js):
                continue
            for j in js[np.argsort(appearance[i, js])[-8:]]:
                appearance_pairs[i, int(j)] = float(appearance[i, j])
            js = js[(distance[i, js] < 2.5) & (direction[i, js] > np.cos(np.radians(75)))]
            spatial_score = overlap[i, js] + .25*appearance[i, js]
            for k in np.argsort(spatial_score)[-8:]:
                spatial_pairs[i, int(js[k])] = float(spatial_score[k])
        def diverse_rank(pairs):
            unique, repeat, bins = [], [], set()
            for i, j in sorted(pairs, key=lambda p: (-pairs[p], p)):
                bucket = (i//8, j//8)
                (repeat if bucket in bins else unique).append((i, j))
                bins.add(bucket)
            return unique + repeat
        return (_round_robin([diverse_rank(appearance_pairs), diverse_rank(spatial_pairs)]),
                len(appearance_pairs), len(spatial_pairs))

    long_rank, long_appearance, long_spatial = rank_group(eligible & long_mask)
    short_rank, short_appearance, short_spatial = rank_group(eligible & ~long_mask)
    ranked = _round_robin([long_rank, short_rank])
    report["eligible_pairs"] = int(eligible.sum())
    report["eligible_long_pairs"] = int((eligible & long_mask).sum())
    report["appearance_shortlist_pairs"] = long_appearance + short_appearance
    report["spatial_shortlist_pairs"] = long_spatial + short_spatial
    report["long_shortlist_pairs"] = len(long_rank)
    report["short_shortlist_pairs"] = len(short_rank)
    cache = {}
    def depth(k):
        if k not in cache:
            value = np.load(prepared / selected[k]["depth"], mmap_mode="r", allow_pickle=False)
            if value.shape != images.shape[2:] or value.dtype.kind != "f":
                raise ValueError("Prepared depth must be registered floating-point metric depth")
            cache[k] = value
            if len(cache) > 24:
                cache.pop(next(iter(cache)))
        return cache[k]
    edges = []
    counts = Counter()
    # SIFT handles larger viewpoint/illumination changes than ORB. Extract
    # lazily and cache only a bounded set of float descriptors.
    sift = cv2.SIFT_create(nfeatures=1600, contrastThreshold=.02)
    sift_cache = {}
    def sift_features(k):
        if k not in sift_cache:
            sift_cache[k] = _features(images[k], sift, binary=False)
            if len(sift_cache) > 64:
                sift_cache.pop(next(iter(sift_cache)))
        return sift_cache[k]

    for i, j in ranked[:max_candidates]:
        if len(edges) >= max_edges:
            break
        attempt = {"i": i, "j": j, "frame_i": int(frames[i]), "frame_j": int(frames[j]),
                   "time_separation_s": float(seconds[j]-seconds[i]),
                   "appearance_score": float(appearance[i,j]),
                   "prior_camera_distance_m": float(distance[i,j])}
        # A cluster of nearly identical loops should not overwhelm odometry.
        if any(abs(i-e["i"]) <= 2 and abs(j-e["j"]) <= 2 for e in edges):
            attempt["reason"] = "redundant_cluster"
        else:
            attempts_by_method = []
            for method, binary in (("ORB", True), ("SIFT", False)):
                uvi, desi = features[i] if binary else sift_features(i)
                uvj, desj = features[j] if binary else sift_features(j)
                matches = _mutual_matches(desi, desj, binary=binary)
                stats = {"descriptor": method, "mutual_matches": len(matches)}
                transform = None
                if len(matches) < 25:
                    reason = "insufficient_mutual_matches"
                else:
                    da, db = depth(i), depth(j)
                    u, v = uvi[matches[:, 0]], uvj[matches[:, 1]]
                    # Independent 2-D epipolar geometry helps remove residual
                    # mismatches under larger baseline. Never use F for scale.
                    # Near-stationary/planar degeneracy may prevent F fitting;
                    # in that case retain all matches for the metric tests.
                    _, mask = cv2.findFundamentalMat(u, v, cv2.FM_RANSAC, 1.5, .999)
                    if mask is not None and mask.size == len(u):
                        keep = mask.ravel().astype(bool)
                        if keep.sum() >= 25 and keep.mean() >= .4:
                            u, v = u[keep], v[keep]
                    stats["epipolar_filtered_matches"] = len(u)
                    p, q = _sample_points(da, u, intrinsics[i]), _sample_points(db, v, intrinsics[j])
                    valid = np.isfinite(p).all(1) & np.isfinite(q).all(1)
                    prior = np.linalg.inv(c2w[j]) @ c2w[i]
                    transform, reason, geometry = _verify(p[valid], q[valid], u[valid], v[valid], da, db,
                                                        intrinsics[i], intrinsics[j], prior, seed=seed+i*n+j,
                                                        gravity_source=c2w[i, :3, :3].T @ [0., 1., 0.],
                                                        gravity_target=c2w[j, :3, :3].T @ [0., 1., 0.])
                    stats.update(geometry)
                stats["reason"] = reason
                attempts_by_method.append(stats)
                if transform is not None:
                    # Conservative floors reflect depth calibration and correlated
                    # feature errors; never use an overconfident 1/sqrt(N) scale.
                    translation_sigma = max(.025, stats["rmse_m"])
                    rotation_sigma = max(1., np.degrees(np.arctan(stats["rmse_m"] /
                                                max(.2, stats["source_spread_m"][1]))))
                    attempt.update(stats)
                    edges.append({"i": i, "j": j, "transform": transform,
                                  "translation_sigma": float(translation_sigma),
                                  "rotation_sigma_deg": float(rotation_sigma),
                                  "confidence": 1.0, "verification": dict(attempt)})
                    attempt["transform_source_to_target"] = transform.tolist()
                    break
            attempt.update(stats)
            attempt["descriptor_attempts"] = attempts_by_method
        counts[attempt["reason"]] += 1
        report["attempts"].append(attempt)
    report.update(attempted_pairs=len(report["attempts"]), accepted_edges=len(edges),
                  attempted_long_pairs=sum(a["time_separation_s"] >= max(30., min_time_separation) for a in report["attempts"]),
                  accepted_long_edges=sum(e["verification"]["time_separation_s"] >= max(30., min_time_separation) for e in edges),
                  reasons=dict(counts))
    return edges, report
