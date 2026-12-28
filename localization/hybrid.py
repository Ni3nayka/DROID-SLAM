"""Causal DROID odometry aligned to an independently localized map."""

from collections import deque
from dataclasses import dataclass
import time

import cv2
import numpy as np

from .hybrid_alignment import Anchor, fit_alignment
from .live_matcher import MatchRequest
from .pose import PoseEstimate
from .realtime import LiveConfig


@dataclass(frozen=True)
class OdometryFrame:
    frame_id: int
    stamp_ns: int
    received: float
    transform: np.ndarray


class HybridTracker:
    def __init__(self, matcher, odometry, config=LiveConfig(), clock=time.monotonic, search=None):
        self.matcher, self.odometry, self.live_config, self.clock = matcher, odometry, config, clock
        self.search = search
        self.history = deque(maxlen=config.history_frames)
        self.anchors = deque(maxlen=12)
        self.generation = 0
        self.native_generation = odometry.generation
        self.state = "INITIALIZING"
        self.alignment = self.anchor = None
        self.last_stamp_ns = self.last_frame_id = None
        self.last_shape = self.last_K = None
        self.initial_started = None
        self.trusted_center = self.trusted_stamp_ns = None
        self.last_request = self.last_global = -float("inf")
        self.force_global = True
        self.ever_localized = self.was_tracking = False
        self.available_ids = set(matcher.info["reference_ids"])
        self.initial_center = np.asarray(matcher.info["first_center"], dtype=np.float64).reshape(3) if search else None
        if search and not np.isfinite(self.initial_center).all():
            raise ValueError("Invalid initial map camera position")
        self.counters = dict.fromkeys(("matching_results", "accepted_matches", "expired_results", "conflicts",
            "resets", "motion_rejections", "support_rejections", "alignment_rejections",
            "anchor_candidates", "warmup_frames", "odometry_frames", "deadline_misses"), 0)
        self.match_times = deque(maxlen=10000)

    @property
    def stats(self):
        return dict(self.counters, native=dict(self.odometry.stats), generation=self.generation)

    def diagnostics(self):
        anchor = self.anchor
        return {"odometry_generation": self.generation,
                "anchor_frame_id": anchor.frame_id if anchor else None,
                "anchor_stamp_ns": anchor.stamp_ns if anchor else None,
                "anchor_method": anchor.method if anchor else None,
                "anchor_reprojection_error_px": anchor.error if anchor else None,
                "odometry_scale_to_map": self.alignment.scale if self.alignment else None,
                "tracking_stats": self.stats}

    def mark_stale(self):
        self.state = "STALE"
        self.was_tracking = False

    def _clear_alignment(self):
        self.alignment = self.anchor = None
        self.anchors.clear()
        self.history.clear()
        self.generation += 1  # also invalidates a pending matcher request
        self.force_global = True
        self.was_tracking = False

    def invalidate(self, state="STALE", *, reset_prior=False):
        self.odometry.reset()
        if reset_prior:
            self.trusted_center = self.trusted_stamp_ns = self.initial_started = None
        self.native_generation = self.odometry.generation
        self._clear_alignment()
        self.last_stamp_ns = self.last_shape = self.last_K = None
        self.state = state
        self.counters["resets"] += 1

    def _region(self, stamp_ns):
        if not self.search:
            return None, None
        if self.trusted_center is None:
            center, start, radius = self.initial_center, self.initial_started, self.search.initial_radius
        else:
            center, start, radius = self.trusted_center, self.trusted_stamp_ns, self.search.tracking_radius
        return center.copy(), radius + self.search.max_speed * max(0., (stamp_ns-start)/1e9)

    def _inside_region(self, center, stamp_ns):
        prior, radius = self._region(stamp_ns)
        return prior is None or np.linalg.norm(center - prior) <= radius

    def _consume(self, result, stamp_ns):
        self.counters["matching_results"] += 1
        self.match_times.append(result.duration_ms)
        req = result.request
        frame = next((f for f in self.history if f.frame_id == req.frame_id), None)
        if (req.generation != self.generation or frame is None or
                self.clock() - frame.received > self.live_config.history_seconds or
                (stamp_ns - frame.stamp_ns) / 1e9 > self.live_config.verification_seconds or
                (self.anchor is not None and frame.stamp_ns <= self.anchor.stamp_ns)):
            self.counters["expired_results"] += 1
            return "expired_map_result"
        pose = result.pose
        if pose is None:
            self.force_global = True
            if result.reason == "ambiguous_place":
                self._clear_alignment()
            return result.reason
        minimum = req.min_inliers
        if minimum is not None and len(pose.uv) < minimum:
            self.counters["support_rejections"] += 1
            self.force_global = True
            return "map_support_rejected"
        center = pose.center
        if ((req.center is not None and np.linalg.norm(center - req.center) > req.radius) or
                not self._inside_region(center, frame.stamp_ns)):
            self.counters["motion_rejections"] += 1
            self.force_global = True
            return "map_motion_rejected"
        depth = float(np.median(np.linalg.norm(pose.xyz - center, axis=1)))
        if not np.isfinite(depth) or depth <= 0 or not np.isfinite(center).all():
            self.counters["support_rejections"] += 1
            return "map_support_rejected"
        method = "map_global" if req.global_search or (req.reference_ids is None and req.center is None) else "map_local"
        anchor = Anchor(frame.frame_id, frame.stamp_ns, frame.transform, center.copy(), pose.rotation.T,
                        depth, pose.reference_ids.copy(), method, float(pose.median_error))
        self.counters["anchor_candidates"] += 1
        if self.alignment is not None and not self.alignment.agrees(anchor):
            self.counters["conflicts"] += 1
            self._clear_alignment()
            return "map_pose_conflict"
        alignment = fit_alignment(self.anchors, anchor)
        self.anchors.append(anchor)
        if alignment is None:
            self.counters["alignment_rejections"] += 1
            self.force_global = True
            return "awaiting_map_scale" if self.alignment is None else "map_alignment_unconfirmed"
        if self.alignment is not None:
            # Bound a correction at the current frame as well as at the matched
            # frame, so a delayed result cannot produce a large extrapolation jump.
            current = self.history[-1].transform
            before, _ = self.alignment.transform(current)
            after, _ = alignment.transform(current)
            if np.linalg.norm(after - before) > .06 * depth:
                self.counters["conflicts"] += 1
                self._clear_alignment()
                return "map_pose_conflict"
        self.alignment, self.anchor = alignment, anchor
        self.trusted_center, self.trusted_stamp_ns = anchor.center.copy(), anchor.stamp_ns
        self.force_global = False
        self.counters["accepted_matches"] += 1
        return "ok"

    def _submit(self, frame, bgr, K):
        now = self.clock()
        global_due = self.alignment is None or self.force_global or now-self.last_global >= self.live_config.global_seconds
        if self.matcher.busy or (not global_due and now-self.last_request < self.live_config.refresh_seconds):
            return
        center, radius = self._region(frame.stamp_ns)
        ids = None if global_due else sorted({j for i in np.unique(self.anchor.reference_ids)
                                             for j in range(int(i)-3, int(i)+4)} & self.available_ids)
        known_start = self.search and not self.ever_localized and (frame.stamp_ns-self.initial_started)/1e9 < self.search.initial_timeout
        minimum = self.search.global_min_inliers if self.search and global_due and not known_start else None
        request = MatchRequest(frame.frame_id, self.generation, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), K.copy(),
                               ids, center, radius, self.search.max_references if self.search else None,
                               minimum, global_search=bool(global_due and not known_start))
        if self.matcher.submit(request):
            self.last_request = now
            if global_due:
                self.last_global = now

    def process_frame(self, frame_id, bgr, K, received, stamp_ns, deadline=None):
        config = self.live_config
        deadline = min(received + config.max_frame_age, deadline) if deadline is not None else received + config.max_frame_age
        if self.last_frame_id is not None and frame_id <= self.last_frame_id:
            raise ValueError("Frame IDs must increase monotonically")
        self.last_frame_id = frame_id
        if self.clock() > deadline:
            self.counters["deadline_misses"] += 1
            self.mark_stale()
            return None, "lost", "frame_too_old"
        if self.last_stamp_ns is not None:
            gap = (stamp_ns - self.last_stamp_ns) / 1e9
            calibration_changed = bgr.shape != self.last_shape or not np.array_equal(K, self.last_K)
            if gap <= 0 or gap > config.max_tracking_gap or calibration_changed:
                self.invalidate("LOST", reset_prior=gap <= 0 or calibration_changed)
        if self.initial_started is None or stamp_ns < self.initial_started:
            self.initial_started = stamp_ns
        self.last_stamp_ns, self.last_shape, self.last_K = stamp_ns, bgr.shape, K.copy()
        transform = self.odometry.track(frame_id, bgr, K)
        if self.odometry.generation != self.native_generation:
            self.native_generation = self.odometry.generation
            self._clear_alignment()
            self.counters["resets"] += 1
        if transform is None:
            self.counters["warmup_frames"] += 1
            if self.clock() > deadline:
                self.counters["deadline_misses"] += 1
                self.mark_stale()
                return None, "lost", "processing_deadline_exceeded"
            self.was_tracking = False
            self.state = "LOST" if self.ever_localized else "INITIALIZING"
            return None, "lost", "droid_warmup_or_no_pose"
        self.counters["odometry_frames"] += 1
        frame = OdometryFrame(frame_id, stamp_ns, received, transform.copy())
        self.history.append(frame)
        while self.history and self.clock() - self.history[0].received > config.history_seconds:
            self.history.popleft()
        # Independent map matching works on bounded historical observations.
        # Even if this frame missed its publication deadline during DROID, it
        # may support future alignment. Only the current pose has the strict
        # publication deadline, checked below after map matching bookkeeping.
        reason = "awaiting_map_scale" if self.alignment is None else "ok"
        if self.anchor is not None and (stamp_ns-self.anchor.stamp_ns)/1e9 > config.verification_seconds:
            self._clear_alignment()
            reason = "map_verification_expired"
        # Prune old scale hypotheses also during bootstrap.
        while self.anchors and (stamp_ns-self.anchors[0].stamp_ns)/1e9 > config.verification_seconds:
            self.anchors.popleft()
        result = self.matcher.poll()
        if result is not None:
            reason = self._consume(result, stamp_ns)
        pose = None
        if self.alignment is not None:
            center, rotation = self.alignment.transform(transform)
            if self._inside_region(center, stamp_ns):
                pose = PoseEstimate.from_camera_pose(center, rotation, method="droid_odometry")
            else:
                self.counters["motion_rejections"] += 1
                self._clear_alignment()
                reason = "odometry_motion_rejected"
        # Reinsert only the current frame after invalidation; old requests
        # cannot match this new generation.
        if self.clock() - frame.received <= config.history_seconds:
            if not self.history:
                self.history.append(frame)
            self._submit(frame, bgr, K)
        if self.clock() > deadline:
            self.counters["deadline_misses"] += 1
            self.mark_stale()
            return None, "lost", "processing_deadline_exceeded"
        if pose is None:
            self.state = "LOST" if self.ever_localized else "INITIALIZING"
            self.was_tracking = False
            return None, "lost", reason
        status = "relocalized" if self.ever_localized and not self.was_tracking else "localized"
        self.ever_localized = self.was_tracking = True
        self.state = "TRACKING"
        return pose, status, reason
