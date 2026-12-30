"""Measured relative DROID factors from a common synchronous frontend snapshot."""

from dataclasses import dataclass
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from localization.droid_odometry import NativeDroidOdometry, _camera_in_odometry, _current_native_pose
from localization.fixed_map.geometry import visible_projection


@dataclass(frozen=True)
class NativeConfig:
    buffer: int = 256
    min_weight: float = .05
    min_points: int = 100
    min_coverage: float = .035
    min_cells: int = 4
    max_point_residual_px: float = 8.
    max_median_residual_px: float = 4.
    max_translation_depth_fraction: float = .35
    max_angle_degrees: float = 35.
    verification_updates: int = 2


@dataclass(frozen=True)
class RelativeMeasurement:
    frame_id: int
    generation: int
    native_pose: np.ndarray | None
    previous_frame: int | None
    relative: np.ndarray | None
    evidence: dict


def dense_quality(coords, visible, target, weights, disparity, config=NativeConfig()):
    """Use actual DROID projected/target pixels, confidence and source depth."""
    coords, target, weights, disparity = map(np.asarray, (coords, target, weights, disparity))
    h, w = disparity.shape
    residual = np.linalg.norm(target - coords, axis=-1) * 8.
    confidence = np.mean(weights, axis=-1)
    bounded = (np.isfinite(coords).all(axis=-1) & np.isfinite(target).all(axis=-1)&
             (coords[..., 0] >= 0) & (coords[..., 0] <= w - 1) & (coords[..., 1] >= 0) & (coords[..., 1] <= h - 1)&
             (target[..., 0] >= 0) & (target[..., 0] <= w - 1) & (target[..., 1] >= 0) & (target[..., 1] <= h - 1))
    valid = (np.asarray(visible).reshape(h, w).astype(bool) & bounded & np.isfinite(disparity) & (disparity > 0)&
           np.isfinite(confidence) & np.isfinite(residual) & (confidence >= config.min_weight)&
           (residual <= config.max_point_residual_px))
    points = coords[valid].astype(np.float32)
    support = len(points)
    coverage = float(cv2.contourArea(cv2.convexHull(points)) / (h * w)) if support >= 3 else 0.
    tiles = np.clip((points / [w, h] * 4).astype(int), 0, 3)
    cells = len(np.unique(tiles, axis=0)) if support else 0
    med = float(np.median(residual[valid])) if support else None
    depth = float(np.median(1. / disparity[valid])) if support else None
    reason = 'ok'
    if support < config.min_points:
        reason = 'insufficient_relative_support'
    elif coverage < config.min_coverage or cells < config.min_cells:
        reason = 'insufficient_relative_coverage'
    elif med > config.max_median_residual_px:
        reason = 'relative_residual_too_large'
    return dict(accepted=reason == 'ok', reason=reason, support=support, coverage=coverage, occupied_cells=cells,
                median_residual_px=med, median_weight=float(np.median(confidence[valid])) if support else None,
                source_depth_native_units=depth)


def relative_from_snapshot(previous, current):
    return np.linalg.inv(previous) @ current


def valid_transform(matrix):
    return (matrix is not None and np.shape(matrix) == (4, 4) and np.isfinite(matrix).all() and
            np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6) and
            np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4) and
            abs(np.linalg.det(matrix[:3, :3]) - 1.) < 1e-4)


def relative_gate(relative, evidence, config=NativeConfig()):
    quality = [q for q in evidence if q.get('accepted')]
    if not valid_transform(relative) or not quality:
        return False, 'unconfirmed_relative_geometry', None, None
    depth = np.median([q['source_depth_native_units'] for q in quality])
    ratio = float(np.linalg.norm(relative[:3, 3]) / max(float(depth), 1e-6))
    angle = float(np.degrees(Rotation.from_matrix(relative[:3, :3]).magnitude()))
    ok = ratio <= config.max_translation_depth_fraction and angle <= config.max_angle_degrees
    return ok, 'ok' if ok else 'relative_step_limit', ratio, angle


class MeasuredDroidOdometry(NativeDroidOdometry):
    """Reuse actual DROID tracking; export only independently supported edge pairs."""
    def __init__(self, weights, config=NativeConfig()):
        super().__init__(weights=weights, buffer=config.buffer)
        self.config = config
        self.previous = None
        self.edge_stats = dict(accepted=0, rejected=0, frontend=0, rechecked=0)

    def reset(self):
        super().reset()
        self.previous = None

    @staticmethod
    def _index(video, tick):
        hits = (video.tstamp[:video.counter.value] == tick).nonzero().flatten()
        return int(hits[-1].item()) if len(hits) else None

    @torch.no_grad()
    def _graph_evidence(self, first, second):
        graph = self._session.frontend.graph
        video = self._session.video
        evidence = []
        for ii, jj, target, weight in ((graph.ii, graph.jj, graph.target, graph.weight),
                                    (graph.ii_inac, graph.jj_inac, graph.target_inac, graph.weight_inac)):
            pairs = ((ii == first) & (jj == second)) | ((ii == second) & (jj == first))
            if not pairs.any():
                continue
            source, dest = ii[pairs], jj[pairs]
            count = video.counter.value
            disps = video.disps[None, :count]
            source_valid = torch.isfinite(disps) & (disps > 0)
            safe_disps = torch.where(source_valid, disps, 1.)
            coords, visible, _, _ = visible_projection(
                video.poses[None, :count], safe_disps, video.intrinsics[None, :count],
                source, dest, source_valid)
            targets = target[:, pairs]
            weights = weight[:, pairs]
            for k in range(len(source)):
                q = dense_quality(coords[0, k].cpu().numpy(), visible[0, k].cpu().numpy(),
                                targets[0, k].cpu().numpy(), weights[0, k].cpu().numpy(),
                                video.disps[source[k]].cpu().numpy(), self.config)
                q.update(source='frontend_factor', source_tick=int(video.tstamp[source[k]].item()),
                         target_tick=int(video.tstamp[dest[k]].item()))
                evidence.append(q)
        return evidence

    @staticmethod
    def _pose_vector(transform):
        r = transform[:3, :3].T
        return np.r_[-r @ transform[:3, 3], Rotation.from_matrix(r).as_quat()].astype(np.float32)

    @torch.no_grad()
    def _recheck(self, source_index, query_transform, bgr, K, tick):
        """Reproject a retained keyframe and measure a fresh DROID dense factor.

        This checks a filler (or an absent frontend edge) at its snapshot pose;
        no match confidence is inferred merely from finite interpolated poses.
        """
        from modules.corr import CorrBlock
        from geom.projective_ops import coords_grid
        video = self._session.video
        network = self._session.net
        device = video.poses.device
        source_pose = video.poses[source_index]
        dest_pose = torch.as_tensor(self._pose_vector(query_transform), device=device)
        poses = torch.stack((source_pose, dest_pose))[None]
        disparity = video.disps[source_index]
        depth = torch.stack((disparity, torch.ones_like(disparity)))[None]
        good = torch.isfinite(depth) & (depth > 0)
        depth = torch.where(good, depth, 1.)
        intr = torch.stack((video.intrinsics[source_index], torch.as_tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], device=device, dtype=torch.float32) / 8.))[None]
        ii = torch.tensor([0], device=device)
        jj = torch.tensor([1], device=device)
        coords, valid, _, _ = visible_projection(poses, depth, intr, ii, jj, good)
        image = torch.from_numpy(np.ascontiguousarray(bgr)).permute(2, 0, 1)[None, None].to(device)
        fmap, _, _ = network.extract_features(image)
        src = video.fmaps[source_index, 0].float()[None, None]
        corr = CorrBlock(src, fmap.float())(coords)
        net = video.nets[source_index].float()[None, None]
        inp = video.inps[source_index].float()[None, None]
        base = coords_grid(disparity.shape[0], disparity.shape[1], device=device)
        target = coords.clone()
        for _ in range(self.config.verification_updates):
            motion = torch.cat((coords - base, target - coords), dim=-1).permute(0, 1, 4, 2, 3).clamp(-64., 64.)
            net, delta, weight = network.update(net, inp, corr, motion)
            target = coords + delta.float()
        q = dense_quality(coords[0, 0].cpu().numpy(), valid[0, 0].cpu().numpy(), target[0, 0].cpu().numpy(),
                        weight[0, 0].float().cpu().numpy(), disparity.cpu().numpy(), self.config)
        q.update(source='fresh_factor', source_tick=int(video.tstamp[source_index].item()), target_tick=int(tick))
        return q

    @torch.no_grad()
    def measure(self, frame_id, image, K):
        prior = self.previous
        transform = super().track(frame_id, image, K)
        tick = self._tick - 1
        self.previous = (frame_id, self.generation, tick, image.copy(), K.copy())
        base = dict(source='native', generation=self.generation, frame_id=frame_id, native_ready=transform is not None)
        if transform is None or prior is None or prior[1] != self.generation:
            base.update(accepted=False, reason='native_warmup' if transform is None else 'new_native_generation')
            return RelativeMeasurement(frame_id, self.generation, transform, None, None, base)
        previous_id, _, previous_tick, previous_image, previous_K = prior
        video = self._session.video
        first = self._index(video, previous_tick)
        second = self._index(video, tick)
        evidence = []
        previous_transform = None
        if first is not None:
            previous_transform = _camera_in_odometry(video.poses[first])
        elif previous_tick >= float(video.tstamp[0].item()):
            # Re-evaluate the prior filler using the same updated graph snapshot.
            qimage = torch.from_numpy(np.ascontiguousarray(previous_image)).permute(2, 0, 1)[None]
            qK = torch.tensor([previous_K[0, 0], previous_K[1, 1], previous_K[0, 2], previous_K[1, 2]], dtype=torch.float32)
            native, _ = _current_native_pose(self._session, previous_tick, qimage, qK)
            previous_transform = _camera_in_odometry(native)
        if previous_transform is not None:
            if first is not None and second is not None:
                evidence = self._graph_evidence(first, second)
            if not any(q['accepted'] for q in evidence):
                if first is not None:
                    evidence.append(self._recheck(first, transform, image, K, tick))
                elif second is not None:
                    evidence.append(self._recheck(second, previous_transform, previous_image, previous_K, previous_tick))
                else:
                    # Both fillers must be observed against the same retained
                    # keyframe. One successful comparison alone cannot join them.
                    anchor = video.counter.value - 1
                    a = self._recheck(anchor, previous_transform, previous_image, previous_K, previous_tick)
                    b = self._recheck(anchor, transform, image, K, tick)
                    if not (a['accepted'] and b['accepted']):
                        for comparison in (a, b):
                            comparison['individual_accepted'] = comparison['accepted']
                            comparison['individual_reason'] = comparison['reason']
                            comparison.update(accepted=False, reason='common_anchor_pair_unconfirmed')
                    evidence.extend((a, b))
        z = relative_from_snapshot(previous_transform, transform) if previous_transform is not None else None
        ok, reason, ratio, angle = relative_gate(z, evidence, self.config)
        base.update(accepted=ok, reason=reason, previous_frame=previous_id, previous_tick=previous_tick, current_tick=tick,
                    source='frontend_factor' if any(q['accepted'] and q['source'] == 'frontend_factor' for q in evidence) else 'fresh_factor',
                    measurements=evidence, translation_depth_fraction=ratio, angle_degrees=angle)
        self.edge_stats['accepted' if ok else 'rejected'] += 1
        if ok:
            self.edge_stats['frontend' if base['source'] == 'frontend_factor' else 'rechecked'] += 1
        return RelativeMeasurement(frame_id, self.generation, transform, previous_id, z if ok else None, base)
