"""Sequential fixed-map localization, independent of the DROID CUDA backend."""

from collections import deque
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .pose import PoseEstimate


@dataclass(frozen=True)
class FixedMapTrackerConfig:
    window_size: int = 1
    ambiguity_score_ratio: float = .85
    ambiguity_translation_fraction: float = .12
    ambiguity_angle_degrees: float = 15.
    max_tracking_gap_sec: float = .5
    max_prediction_ratio: float = 2.
    prediction_damping: float = .5
    static_thumbnail_mae_threshold: float = 1.
    periodic_check_interval: int = 60

    def __post_init__(self):
        if self.periodic_check_interval < 1:
            raise ValueError("Periodic DROID verification interval must be positive")
        if self.window_size not in (1, 2):
            raise ValueError("Fixed-map window size must be 1 or 2")
        values = (self.ambiguity_score_ratio, self.ambiguity_translation_fraction,
                  self.ambiguity_angle_degrees, self.max_tracking_gap_sec, self.max_prediction_ratio,
                  self.prediction_damping, self.static_thumbnail_mae_threshold)
        if not np.isfinite(values).all() or min(values) <= 0 or self.ambiguity_score_ratio > 1 or self.prediction_damping > 1:
            raise ValueError("Invalid fixed-map tracking thresholds")


@dataclass
class FixedMapResult:
    sample: object
    query: object
    candidate: object
    status: str
    reason: str
    initialization: str
    bootstrap_pnp_calls: int
    attempts: list = field(default_factory=list)
    windows: list = field(default_factory=list)
    window_reset_reason: str | None = None
    thumbnail_mae: float | None = None

    @property
    def pose(self):
        if self.candidate is None:
            return None
        # CSV pose-only records must have empty PnP statistics. Dense metrics
        # and reference IDs belong in diagnostics.jsonl.
        pose = self.candidate.pose
        method = "droid_fixed_map_window" if self.temporal_edges else "droid_fixed_map"
        return PoseEstimate.from_camera_pose(pose.center, pose.rotation.T, method)

    @property
    def temporal_edges(self):
        return sum(int(window["temporal_edges"]) for window in self.windows if window["accepted"])

    @property
    def reference_ids(self):
        return tuple(self.candidate.diagnostics.get("reference_ids", ())) if self.candidate else ()

    def diagnostics(self):
        dense = self.candidate.diagnostics if self.candidate else None
        return {"frame_index": self.sample.index, "timestamp_sec": self.sample.timestamp,
                "pts": self.sample.pts, "time_base": self.sample.time_base,
                "timestamp_source": self.sample.timestamp_source, "status": self.status,
                "reason": self.reason, "initialization": self.initialization,
                "bootstrap_pnp_calls": self.bootstrap_pnp_calls, "reference_ids": list(self.reference_ids),
                "dense": dense, "score": float(self.candidate.score) if self.candidate else None,
                "attempts": self.attempts, "windows": self.windows, "temporal_edges": self.temporal_edges,
                "window_reset_reason": self.window_reset_reason, "thumbnail_mae_gray_levels": self.thumbnail_mae}


@dataclass
class PoseGroup:
    started_sec: float
    latest: FixedMapResult


class FixedMapTracker:
    """Use SIFT/PnP to propose a seed until DROID first accepts a map pose."""

    def __init__(self, solver, database, pose_config, reference_map, config=FixedMapTrackerConfig()):
        self.solver = solver
        self.database = database
        self.pose_config = pose_config
        self.config = config
        self.bootstrap_closed = False
        self.pose_groups = deque(maxlen=2)
        self.last_accepted = None
        self.last_sample = None
        self.last_K = None
        self.last_shape = None
        self.last_thumbnail = None
        self.pending = None
        self.last_global_check_frame = None
        # Map units are arbitrary. Derive a robust length scale from the
        # fixed depth samples to compare competing poses, not their PnP support.
        depths = []
        for disparity in reference_map.disps:
            coarse = disparity[::8, ::8]
            valid = coarse[np.isfinite(coarse) & (coarse > 0)]
            if len(valid):
                depths.append(1. / float(np.median(valid)))
        self.depth_scale = float(np.median(depths)) if depths else None
        self.stats = dict(bootstrap_pnp_calls=0, bootstrap_confirmed_frame=None,
                          local_searches=0, global_searches=0, ambiguous_frames=0,
                          periodic_checks=0, periodic_conflicts=0,
                          window_pairs_attempted=0, window_pairs_accepted=0, temporal_edges=0)

    @property
    def parameters(self):
        return dict(asdict(self.config), ambiguity_depth_scale_map_units=self.depth_scale,
                    bootstrap_pnp_counter="calls to FeatureDatabase.localize (SIFT/PnP attempts)",
                    prediction_history="last accepted pose in each of two distinct image groups; timing from group starts")

    @staticmethod
    def _valid(candidate):
        if candidate is None or candidate.pose is None or not np.isfinite(candidate.score):
            return False
        pose = candidate.pose
        return bool(np.isfinite(pose.rvec).all() and np.isfinite(pose.tvec).all())

    def _agree(self, first, second):
        a, b = first.pose, second.pose
        distance = np.linalg.norm(a.center - b.center)
        angle = Rotation.from_matrix(a.rotation @ b.rotation.T).magnitude()
        tolerance = self.config.ambiguity_translation_fraction * (self.depth_scale or 0.)
        return distance <= tolerance and angle < np.deg2rad(self.config.ambiguity_angle_degrees)

    def _search(self, query, prior, reference_ids, global_search):
        if global_search:
            self.stats["global_searches"] += 1
        else:
            self.stats["local_searches"] += 1
        candidates = self.solver.localize(query, prior, reference_ids=reference_ids,
                                          global_search=global_search)
        details = {"global_search": global_search, "reference_ids_hint": list(reference_ids),
                   "candidates": [{"accepted_geometry": self._valid(c),
                                   "score": float(c.score) if np.isfinite(c.score) else None,
                                   "diagnostics": c.diagnostics} for c in candidates]}
        valid = sorted((c for c in candidates if self._valid(c)), key=lambda c: c.score, reverse=True)
        if not valid:
            rejected = sorted((c for c in candidates if np.isfinite(c.score)),
                              key=lambda c: c.score, reverse=True)
            reason = rejected[0].diagnostics.get("reason", "no_dense_solution") if rejected else "no_dense_solution"
            if reason == "ok":
                reason = "invalid_dense_pose"
            return None, reason, details
        best = valid[0]
        if any(other.score >= self.config.ambiguity_score_ratio * best.score and not self._agree(best, other)
               for other in valid[1:]):
            return None, "ambiguous_place", details
        return best, "ok", details

    def _predict(self, timestamp, same_image):
        latest = self.pose_groups[-1].latest.candidate.pose
        if len(self.pose_groups) == 1 or same_image:
            return latest, "previous_pose"
        previous, current = self.pose_groups
        # Consecutive duplicates can each have an accepted DROID estimate, but
        # their short interval does not measure motion between distinct views.
        # Estimate velocity using group transitions and the latest accepted pose
        # in each group (including any successful window refinement).
        dt = current.started_sec - previous.started_sec
        ratio = self.config.prediction_damping * min(self.config.max_prediction_ratio,
                                                     (timestamp - current.started_sec) / dt)
        older = previous.latest.candidate.pose
        center = latest.center + ratio * (latest.center - older.center)
        old_R, new_R = older.rotation.T, latest.rotation.T
        angular_step = Rotation.from_matrix(old_R.T @ new_R).as_rotvec()
        rotation = new_R @ Rotation.from_rotvec(ratio * angular_step).as_matrix()
        return PoseEstimate.from_camera_pose(center, rotation, "prediction"), "constant_velocity"

    def _discontinuity(self, sample, image, K):
        if self.last_sample is None:
            return False
        gap = sample.timestamp - self.last_sample.timestamp
        return (sample.index != self.last_sample.index + 1 or not 0 < gap <= self.config.max_tracking_gap_sec
                or image.shape != self.last_shape or not np.array_equal(K, self.last_K))

    def process(self, sample, image, K):
        """Return finalized frame records in chronological order (zero, one or two)."""
        discontinuity = self._discontinuity(sample, image, K)
        thumbnail = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
        thumbnail_mae = (float(cv2.absdiff(thumbnail, self.last_thumbnail).mean())
                         if self.last_thumbnail is not None else None)
        same_image = (thumbnail_mae is not None and thumbnail_mae < self.config.static_thumbnail_mae_threshold)
        if discontinuity:
            self.pose_groups.clear()
        continuous = bool(self.pose_groups)
        candidate, query = None, None
        attempts = []
        if not self.bootstrap_closed:
            initialization = "bootstrap_sift_pnp"
            self.stats["bootstrap_pnp_calls"] += 1
            seed, reason = self.database.localize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), K, self.pose_config)
            if seed is not None:
                query = self.solver.prepare(image, K)
                candidate, reason, attempt = self._search(query, seed, tuple(map(int, np.unique(seed.reference_ids))), False)
                attempts.append(attempt)
            else:
                reason = "bootstrap_" + reason
        else:
            query = self.solver.prepare(image, K)
            if continuous:
                prior, initialization = self._predict(sample.timestamp, same_image)
                candidate, reason, attempt = self._search(query, prior, self.last_accepted.reference_ids, False)
                attempts.append(attempt)
                if candidate is None and reason != "ambiguous_place":
                    initialization = "global_recovery"
                    candidate, reason, attempt = self._search(query, prior, self.last_accepted.reference_ids, True)
                    attempts.append(attempt)
                elif (candidate is not None and
                      sample.index - self.last_global_check_frame >= self.config.periodic_check_interval):
                    # Even a locally valid estimate can attach to a repeated
                    # place. Periodically check competing DROID hypotheses.
                    local_candidate = candidate
                    initialization = "periodic_check"
                    self.stats["periodic_checks"] += 1
                    candidate, reason, attempt = self._search(query, local_candidate.pose,
                                                               tuple(local_candidate.diagnostics.get("reference_ids", ())), True)
                    attempts.append(attempt)
                    if candidate is not None:
                        if self._agree(local_candidate, candidate):
                            reason = "periodic_check"
                        else:
                            candidate, reason = None, "periodic_check_pose_conflict"
                    if reason in ("ambiguous_place", "periodic_check_pose_conflict"):
                        self.stats["periodic_conflicts"] += 1
            else:
                initialization = "global_recovery"
                prior = self.last_accepted.candidate.pose
                candidate, reason, attempt = self._search(query, prior, self.last_accepted.reference_ids, True)
                attempts.append(attempt)

        if initialization in ("global_recovery", "periodic_check"):
            self.last_global_check_frame = sample.index
        if candidate is None:
            status = "lost"
            self.pose_groups.clear()
            if reason in ("ambiguous_place", "periodic_check_pose_conflict"):
                self.stats["ambiguous_frames"] += 1
        else:
            status = "relocalized" if self.bootstrap_closed and not continuous else "localized"
            if not self.bootstrap_closed:
                self.bootstrap_closed = True
                self.stats["bootstrap_confirmed_frame"] = sample.index
                self.last_global_check_frame = sample.index
                self.database = None  # Bootstrap is permanently disabled after DROID acceptance.

        result = FixedMapResult(sample, query, candidate, status, reason, initialization,
                                self.stats["bootstrap_pnp_calls"], attempts)
        result.thumbnail_mae = thumbnail_mae
        finalized = []
        if self.config.window_size == 2:
            if candidate is None:
                result.window_reset_reason = "lost"
            elif discontinuity:
                result.window_reset_reason = "discontinuity"
            elif status == "relocalized":
                result.window_reset_reason = "relocalized"
            elif self.pending is None:
                result.window_reset_reason = "no_previous_frame"
            if self.pending is not None:
                if result.window_reset_reason is None:
                    self._refine(self.pending, result)
                finalized.append(self.pending)
                self.pending = None
            if candidate is not None:
                self.pending = result
            else:
                finalized.append(result)
        else:
            finalized.append(result)

        if candidate is not None:
            if not self.pose_groups or not same_image:
                self.pose_groups.append(PoseGroup(sample.timestamp, result))
            else:
                self.pose_groups[-1].latest = result
            self.last_accepted = result
        self.last_sample, self.last_shape, self.last_K = sample, image.shape, K.copy()
        self.last_thumbnail = thumbnail
        return finalized

    def _refine(self, previous, current):
        self.stats["window_pairs_attempted"] += 1
        refined_previous, refined_current, details = self.solver.refine_window(
            previous.query, previous.candidate, current.query, current.candidate)
        details = dict(details, previous_frame=previous.sample.index, current_frame=current.sample.index)
        if details["accepted"]:
            if (not self._valid(refined_previous) or not self._valid(refined_current)
                    or int(details["temporal_edges"]) < 1):
                details.update(accepted=False, reason="invalid_window_result", temporal_edges=0)
            else:
                previous.candidate, current.candidate = refined_previous, refined_current
                self.stats["window_pairs_accepted"] += 1
                self.stats["temporal_edges"] += int(details["temporal_edges"])
        previous.windows.append(details)
        current.windows.append(details)

    def flush(self):
        """Finalize the last accepted frame at EOF, at most once."""
        if self.pending is None:
            return []
        result, self.pending = self.pending, None
        return [result]
