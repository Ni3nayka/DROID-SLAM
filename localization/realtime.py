"""Causal map localization. Only the calling thread owns tracking state."""

from collections import deque
from dataclasses import dataclass
import time

import numpy as np

from .live_matcher import MatchRequest
from .pose import poses_agree
from .tracker import MapTracker, TrackerConfig


@dataclass(frozen=True)
class LiveConfig:
    refresh_seconds: float = .3
    global_seconds: float = 2.
    history_seconds: float = 1.
    history_frames: int = 45
    max_frame_age: float = .15
    max_tracking_gap: float = .25
    verification_seconds: float = 3.
    catchup_budget_ms: float = 25.


@dataclass(frozen=True)
class SpatialSearchConfig:
    """Optional bounded metric search, starting near the first mapped camera.

    This is a position prior, not an orientation or a supplied measurement.
    """
    initial_radius: float = .5
    tracking_radius: float = .8
    max_references: int = 24
    initial_timeout: float = 5.
    max_speed: float = .5
    global_min_inliers: int = 40

    def __post_init__(self):
        if (not np.isfinite(self.initial_radius) or self.initial_radius <= 0
                or not np.isfinite(self.tracking_radius) or self.tracking_radius <= 0
                or not np.isfinite(self.initial_timeout) or self.initial_timeout <= 0
                or not np.isfinite(self.max_speed) or self.max_speed <= 0
                or not isinstance(self.global_min_inliers, int) or self.global_min_inliers < 6
                or not isinstance(self.max_references, int) or self.max_references < 1):
            raise ValueError("Spatial search radii and reference limit must be positive")


@dataclass
class TrackingFrame:
    frame_id: int
    received: float
    gray: object
    K: object


class LiveTracker(MapTracker):
    """Reuse the tested LK/PnP path; offline MapTracker.process is unchanged."""

    def __init__(self, matcher, pose_config, config=LiveConfig(), clock=time.monotonic, search=None):
        super().__init__(None, pose_config, TrackerConfig())
        self.matcher, self.live_config, self.clock = matcher, config, clock
        self.history = deque(maxlen=config.history_frames)
        self.generation = 0
        self.state = "INITIALIZING"
        self.last_received = None
        self.last_frame_id = None
        self.last_request = -float("inf")
        self.last_global = -float("inf")
        self.verified_at = None
        self.force_global = True
        self.available_ids = set(matcher.info["reference_ids"])
        self.search = search
        self.initial_center = (None if search is None else
                               np.asarray(matcher.info["first_center"], dtype=np.float64).reshape(3))
        if self.initial_center is not None and not np.isfinite(self.initial_center).all():
            raise ValueError("Invalid initial map camera position")
        self.initial_started = None
        # Loss invalidates pose publication, not the last supported position.
        # The feasible search region expands with elapsed capture time.
        self.trusted_center = None
        self.trusted_received = None
        self.stats = {name: 0 for name in ("matching_results", "accepted_matches", "expired_results",
                                         "catchup_failures", "conflicts", "resets",
                                         "motion_rejections", "support_rejections")}
        self.match_times = deque(maxlen=10000)

    def invalidate(self, state="STALE"):
        self.previous_pose = None
        self.previous_gray = None
        self.previous_K = None
        self.history.clear()
        self.generation += 1
        self.force_global = True
        self.verified_at = None
        self.state = state
        self.stats["resets"] += 1

    def mark_stale(self):
        self.invalidate()

    def _propagate(self, result):
        request = result.request
        method = ("map_global" if request.global_search or
                  (request.reference_ids is None and request.center is None) else "map_local")
        anchor = next((i for i, f in enumerate(self.history) if f.frame_id == request.frame_id), None)
        if request.generation != self.generation or anchor is None:
            self.stats["expired_results"] += 1
            return None
        frames = list(self.history)[anchor:]
        if self.clock() - frames[0].received > self.live_config.history_seconds:
            self.stats["expired_results"] += 1
            return None
        pose = result.pose
        if request.min_inliers is not None and len(pose.uv) < request.min_inliers:
            self.stats["support_rejections"] += 1
            return None
        if request.center is not None and not self._inside_motion(pose, request.center, request.radius):
            self.stats["motion_rejections"] += 1
            return None
        def validated(current_pose):
            if self.search is not None:
                elapsed = frames[-1].received - frames[0].received
                if (request.center is not None and not self._inside_motion(
                        current_pose, request.center, request.radius + self.search.max_speed * elapsed)):
                    self.stats["motion_rejections"] += 1
                    return None
                if not self._current_motion_allowed(current_pose, frames[-1].received):
                    self.stats["motion_rejections"] += 1
                    return None
            return current_pose

        replay = MapTracker(None, self.pose_config, self.config)
        started = self.clock()
        if len(frames) > 1:
            # Pyramidal LK can usually cover the matcher delay in one step.
            # PnP, positive depth, support area and forward/backward flow checks
            # validate the CURRENT observation; the old pose is never emitted.
            replay.previous_gray, replay.previous_K = frames[0].gray, frames[0].K
            replay.previous_pose = pose
            direct = replay._flow(frames[-1].gray, frames[-1].K)
            if direct is not None:
                direct.method = method
                if (self.clock() - started) * 1000 <= self.live_config.catchup_budget_ms:
                    return validated(direct)
                self.stats["catchup_failures"] += 1
                return None
        for previous, current in zip(frames, frames[1:]):
            if (self.clock() - started) * 1000 > self.live_config.catchup_budget_ms:
                self.stats["catchup_failures"] += 1
                return None
            replay.previous_gray, replay.previous_K = previous.gray, previous.K
            replay.previous_pose = pose
            pose = replay._flow(current.gray, current.K)
            if pose is None or (self.clock() - started) * 1000 > self.live_config.catchup_budget_ms:
                self.stats["catchup_failures"] += 1
                return None
        pose.method = method
        return validated(pose)

    @staticmethod
    def _inside_motion(pose, center, radius):
        return np.linalg.norm(pose.center - center) <= radius

    def _search_region(self, received):
        if self.trusted_center is not None:
            elapsed = max(0., received - self.trusted_received)
            return (self.trusted_center.copy(),
                    self.search.tracking_radius + self.search.max_speed * elapsed)
        elapsed = max(0., received - self.initial_started)
        return (self.initial_center.copy(),
                self.search.initial_radius + self.search.max_speed * elapsed)

    def _current_motion_allowed(self, pose, received):
        if self.search is None:
            return True
        center, radius = self._search_region(received)
        return self._inside_motion(pose, center, radius)

    def process_frame(self, frame_id, gray, K, received):
        config = self.live_config
        if self.last_frame_id is not None and frame_id <= self.last_frame_id:
            raise ValueError("Frame IDs must increase monotonically")
        if self.last_received is not None and received < self.last_received:
            raise ValueError("Capture timestamps must not move backwards")
        self.last_frame_id = frame_id
        if self.clock() - received > config.max_frame_age:
            self.invalidate()
            return None, "lost", "frame_too_old"
        if (self.last_received is not None and received - self.last_received > config.max_tracking_gap):
            self.invalidate("LOST")
        self.last_received = received
        if self.initial_started is None:
            self.initial_started = received
        was_lost = self.previous_pose is None
        pose = self._flow(gray, K)
        if pose is not None and not self._current_motion_allowed(pose, received):
            self.stats["motion_rejections"] += 1
            pose = None
        self.history.append(TrackingFrame(frame_id, received, gray, K))
        while self.history and received - self.history[0].received > config.history_seconds:
            self.history.popleft()
        reason = "ok" if pose is not None else "awaiting_map_match"
        result = self.matcher.poll()
        if result is not None:
            self.stats["matching_results"] += 1
            self.match_times.append(result.duration_ms)
            if result.request.generation != self.generation:
                self.stats["expired_results"] += 1
            elif result.pose is not None:
                corrected = self._propagate(result)
                if corrected is not None:
                    if pose is not None and not poses_agree(pose, corrected):
                        # Never silently snap a tracked camera to a conflicting
                        # place. Invalidate and require a fresh GLOBAL query.
                        self.stats["conflicts"] += 1
                        self.invalidate("LOST")
                        self.history.append(TrackingFrame(frame_id, received, gray, K))
                        pose, reason = None, "map_pose_conflict"
                    else:
                        pose, reason = corrected, "ok"
                        self.verified_at = received
                        self.force_global = False
                        self.stats["accepted_matches"] += 1
                else:
                    self.force_global = True
            else:
                self.force_global = True
                reason = result.reason if pose is None else "tracking_pending_verification"
                if result.reason == "ambiguous_place":
                    self.invalidate("LOST")
                    self.history.append(TrackingFrame(frame_id, received, gray, K))
                    pose, reason = None, "ambiguous_place"
        if pose is not None and (self.verified_at is None or received - self.verified_at > config.verification_seconds):
            pose, reason = None, "map_verification_expired"
            self.force_global = True
        if self.clock() - received > config.max_frame_age:
            self.invalidate()
            return None, "lost", "processing_deadline_exceeded"
        if pose is None:
            self.state = "LOST" if self.ever_localized else "INITIALIZING"
            status = "lost"
        else:
            self.state = "TRACKING"
            status = "relocalized" if was_lost and self.ever_localized else "localized"
            self.ever_localized = True
            if self.search is not None:
                self.trusted_center = pose.center.copy()
                self.trusted_received = received
        self.previous_gray, self.previous_K, self.previous_pose = gray, K, pose
        now = self.clock()
        global_due = pose is None or self.force_global or now - self.last_global >= config.global_seconds
        if not self.matcher.busy and (global_due or now - self.last_request >= config.refresh_seconds):
            ids, center, radius, limit, min_inliers = None, None, None, None, None
            known_start = (self.search is not None and not self.ever_localized
                           and received - self.initial_started < self.search.initial_timeout)
            if self.search is not None:
                limit = self.search.max_references
                center, radius = self._search_region(received)
                if global_due and not known_start:
                    min_inliers = self.search.global_min_inliers
            if not global_due:
                ids = sorted({j for i in np.unique(pose.reference_ids)
                              for j in range(int(i) - 3, int(i) + 4)} & self.available_ids)
            if self.matcher.submit(MatchRequest(frame_id, self.generation, gray, K, ids,
                                                center, radius, limit, min_inliers,
                                                global_search=global_due and not known_start)):
                self.last_request = now
                if global_due:
                    self.last_global = now
        return pose, status, reason


def create_live_tracker(backend, matcher, pose_config, config, *, weights=None, buffer=128, search=None):
    if backend == "lk":
        return LiveTracker(matcher, pose_config, config, search=search)
    if backend == "hybrid":
        from .droid_odometry import NativeDroidOdometry
        from .hybrid import HybridTracker
        odometry = (NativeDroidOdometry(buffer=buffer) if weights is None else
                    NativeDroidOdometry(weights=weights, buffer=buffer))
        return HybridTracker(matcher, odometry, config, search=search)
    raise ValueError(f"Unknown tracking backend: {backend}")


def process_live_frame(tracker, backend, frame_id, image, K, received, stamp_ns, deadline=None):
    if backend == "hybrid":
        return tracker.process_frame(frame_id, image, K, received, stamp_ns, deadline)
    import cv2
    return tracker.process_frame(frame_id, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), K, received)


def pose_message(sample, pose, state, reason, received, published, processing_ms, max_age):
    """JSON-safe current pose. Consumers MUST also check valid_until_monotonic."""
    valid = pose is not None and state == "TRACKING" and published - received <= max_age
    return {"schema_version": 1, "frame_index": sample.index, "timestamp_sec": sample.timestamp,
            "timestamp_source": sample.timestamp_source, "state": state, "valid": valid,
            "reason": reason, "received_monotonic": received, "published_monotonic": published,
            "valid_until_monotonic": received + max_age,
            "frame_age_ms": max(0., published - received) * 1000, "processing_ms": processing_ms,
            "position": pose.center.tolist() if valid else None,
            "quaternion_xyzw": pose.quaternion.tolist() if valid else None,
            "inliers": len(pose.uv) if valid else 0, "matches": pose.matches if valid else 0,
            "reprojection_error_px": pose.median_error if valid else None,
            "method": pose.method if valid else "none", "units": "map_units",
            "orientation": "camera_to_world"}
