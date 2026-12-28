"""Similarity alignment from independently matched camera poses."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Anchor:
    frame_id: int
    stamp_ns: int
    odometry: np.ndarray
    center: np.ndarray
    rotation: np.ndarray
    depth: float
    reference_ids: np.ndarray
    method: str
    error: float


@dataclass(frozen=True)
class Similarity:
    rotation: np.ndarray
    scale: float
    translation: np.ndarray

    def transform(self, odometry):
        return (self.scale * self.rotation @ odometry[:3, 3] + self.translation,
                self.rotation @ odometry[:3, :3])

    def agrees(self, anchor):
        center, rotation = self.transform(anchor.odometry)
        angle = Rotation.from_matrix(rotation @ anchor.rotation.T).magnitude()
        return (angle <= np.deg2rad(12.) and
                np.linalg.norm(center - anchor.center) <= .06 * anchor.depth)


def _fit(anchors):
    """Require observable translation and an independent third correspondence.

    Map baseline and residual thresholds use PnP median scene depth; odometry
    coordinates have arbitrary scale. Pairwise direction guards detect reversed
    translation even when a residual would be small in map units.
    """
    centers_o = np.array([a.odometry[:3, 3] for a in anchors])
    centers_m = np.array([a.center for a in anchors])
    orientations = np.array([a.rotation @ a.odometry[:3, :3].T for a in anchors])
    if not all(np.isfinite(v).all() for v in (centers_o, centers_m, orientations)):
        return None
    u, _, vt = np.linalg.svd(orientations.mean(axis=0))
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    angles = Rotation.from_matrix(orientations @ rotation.T).magnitude()
    if np.max(angles) > np.deg2rad(8.):
        return None
    scene_depth = np.median([a.depth for a in anchors])
    if not np.isfinite(scene_depth) or scene_depth <= 0:
        return None
    span_o = max(np.linalg.norm(x-y) for x, y in combinations(centers_o, 2))
    span_m = max(np.linalg.norm(x-y) for x, y in combinations(centers_m, 2))
    if span_o < 1e-4 or span_m < .015 * scene_depth:
        return None
    # The scale is determined from translation, with orientation determined
    # separately by camera rotations. This also handles straight-line motion.
    xo = (centers_o - centers_o.mean(axis=0)) @ rotation.T
    xm = centers_m - centers_m.mean(axis=0)
    scale = float(np.sum(xo * xm) / np.sum(xo * xo))
    if not np.isfinite(scale) or scale <= 0:
        return None
    # Reject inconsistent directions and scale on resolved baselines. At least
    # two resolved pairs involving all three observations are required.
    resolved = set()
    n_pairs = 0
    for i, j in combinations(range(len(anchors)), 2):
        delta_o = scale * rotation @ (centers_o[j] - centers_o[i])
        delta_m = centers_m[j] - centers_m[i]
        lo, lm = np.linalg.norm(delta_o), np.linalg.norm(delta_m)
        if max(lo, lm) < .015 * scene_depth:
            continue
        if min(lo, lm) < .5 * .015 * scene_depth:
            return None
        if np.dot(delta_o, delta_m) < .90 * lo * lm or abs(lo-lm) > .3 * max(lo, lm):
            return None
        n_pairs += 1
        resolved.update((i, j))
    if n_pairs < 2 or len(resolved) < 3:
        return None
    translation = centers_m.mean(axis=0) - scale * rotation @ centers_o.mean(axis=0)
    residual = np.linalg.norm(scale * centers_o @ rotation.T + translation - centers_m, axis=1)
    if np.max(residual) > min(.06 * scene_depth, .18 * span_m):
        return None
    return Similarity(rotation, scale, translation)


def fit_alignment(previous, latest):
    """Choose a checked triple containing the newest independent map observation."""
    if len(previous) < 2:
        return None
    # Prefer broad baselines to nearby observations affected by PnP noise.
    pairs = sorted(combinations(previous, 2), key=lambda p: -max(
        np.linalg.norm(p[0].center - p[1].center),
        np.linalg.norm(p[0].center - latest.center),
        np.linalg.norm(p[1].center - latest.center)))
    for first, second in pairs:
        alignment = _fit((first, second, latest))
        if alignment is not None:
            return alignment
    return None
