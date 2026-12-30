"""Distinct-frame state machine for fixed-map measurements and bounded odometry."""

from collections import deque
from dataclasses import dataclass, field, asdict, replace
import copy

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from localization.fixed_map_tracker import FixedMapTracker, FixedMapTrackerConfig
from localization.pose import PoseEstimate
from .native import NativeConfig, RelativeMeasurement
from .geometry import (ScaleConfig, ScaleAnchor, fit_scale, has_observable_baseline, pose_matrix, pose_vector,
                       scaled_relative, pose_difference)
from .graph import GraphConfig, refine_graph


@dataclass(frozen=True)
class ContinuousConfig:
    repeat_mae: float = 1.
    active_border_fraction: float = .10
    blank_std: float = 2.
    blank_mean: float = 5.
    max_input_gap_sec: float = .5
    max_repeat_age_sec: float = .5
    max_bridge_age_sec: float = 2.
    max_bridge_edges: int = 75
    max_bridge_path_map_units: float = 15.
    max_provisional_age_sec: float = .35
    max_anchor_history: int = 12
    max_scale_age_sec: float = 4.
    max_scale_change_fraction: float = .30
    max_provisional_observations: int = 6
    map_agreement_depth_fraction: float = .08
    map_agreement_max_position: float = .60
    map_agreement_angle_deg: float = 12.
    # Absolute resolution in map units, three times graph relative sigma.
    # Resolved translations also admit proportional scale uncertainty.
    motion_resolution_map_units: float = .18
    motion_relative_error: float = .30
    motion_direction_cosine: float = .90
    bridge_agreement_depth_fraction: float = .15
    bridge_agreement_max_position: float = 1.
    bridge_agreement_angle_deg: float = 20.
    periodic_check_interval: int = 60
    graph: GraphConfig = GraphConfig()
    scale: ScaleConfig = ScaleConfig()
    native: NativeConfig = NativeConfig()


@dataclass
class Record:
    sample: object
    generation: int
    repeat: bool = False
    representative_frame: int | None = None
    direct: bool = False
    status: str = 'lost'
    reason: str = 'uninitialized'
    initialization: str = 'none'
    segment_id: int | None = None
    chain_id: int | None = None
    chain_pose: np.ndarray | None = None
    chain_path: float = 0.
    chain_step: int = 0
    measurement: RelativeMeasurement | None = None
    raw: np.ndarray | None = None
    final: np.ndarray | None = None
    absolute_pose: np.ndarray | None = None
    absolute_source_frame: int | None = None
    absolute_source_timestamp: float | None = None
    refs: tuple = ()
    candidate: object = None
    attempts: list = field(default_factory=list)
    scale_info: dict | None = None
    scale_check: dict | None = None
    bridge: dict = field(default_factory=dict)
    recovery: dict = field(default_factory=dict)
    repeat_mae: float | None = None
    repeat_luma_source: str | None = None
    correction_id: int | None = None
    bootstrap_pnp_calls: int = 0

    @property
    def index(self):
        return self.sample.index

    @property
    def timestamp(self):
        return self.sample.timestamp


@dataclass(frozen=True)
class Provisional:
    record: Record
    anchor: ScaleAnchor | None
    pose: np.ndarray
    refs: tuple
    candidate: object
    connected_to_trusted: bool


@dataclass(frozen=True)
class ScaleTrial:
    model: object
    anchors: tuple
    diagnostics: dict
    rejected: bool = False


@dataclass(frozen=True)
class Quarantine:
    frame: int
    timestamp: float
    reason: str
    trusted_frame: int | None
    model: object


class ContinuousTracker:
    """Use map hypotheses, real relative observations and independently checked scale.

    All full-resolution images except the native worker's last image and the
    thumbnail/active crop of the last distinct representative are discarded.
    Only the most recent bounded distinct-frame window is jointly optimised;
    compact records are retained for offline chronological output.
    """
    def __init__(self, solver, database, pose_config, reference_map, native, config=ContinuousConfig()):
        self.solver = solver
        # Reuse the old, verified candidate selection/ambiguity gates without
        # committing its old one-frame state transition.
        self.search = FixedMapTracker(solver, database, pose_config, reference_map,
                                    FixedMapTrackerConfig(window_size=1))
        self.database = database
        self.pose_config = pose_config
        self.native = native
        self.config = config
        self.records = []
        self.by_frame = {}
        self.window = deque(maxlen=config.graph.max_nodes)
        self.last_input = None
        self.last_K = None
        self.last_shape = None
        self.last_representative = None
        self.last_crop = None
        self.last_direct = None
        self.direct_history = deque(maxlen=2)
        self.bootstrap_closed = False
        self.in_gap = False
        self.chain_id = 0
        self.segment_id = 0
        self.scale_model = None
        self.scale_anchors = deque(maxlen=config.max_anchor_history)
        self.quarantine = None
        self.metric_established = False
        self.provisional = deque(maxlen=config.max_provisional_observations)
        self.last_global_check = None
        self.graph_events = []
        self.depths = []
        for disp in reference_map.disps:
            coarse = disp[::8, ::8]
            valid = coarse[np.isfinite(coarse) & (coarse > 0)]
            self.depths.append(1. / float(np.median(valid)) if len(valid) else None)
        self.stats = dict(bootstrap_pnp_calls=0, bootstrap_confirmed_frame=None, distinct_frames=0, repeated_frames=0,
                        input_resets=0, blank_frames=0, chain_breaks=0, scale_updates=0, scale_rejections=0, scale_invalidations=0,
                        provisional_observations=0, provisional_conflicts=0, provisional_expired=0,
                        confirmed_recoveries=0, map_relative_conflicts=0, periodic_checks=0, periodic_conflicts=0, periodic_unconfirmed=0, map_ambiguous_frames=0,
                        graph_attempts=0, graph_accepted=0, bridge_distinct_frames=0)

    @property
    def parameters(self):
        return dict(asdict(self.config), map_search=self.search.parameters)

    def _anchor_depth(self, refs):
        values = [self.depths[i] for i in refs if 0 <= i < len(self.depths) and self.depths[i] is not None]
        if values:
            return float(np.median(values))
        return self.search.depth_scale or 1.

    def _clear_chain(self):
        self.scale_model = None
        if self.quarantine is None:
            self.scale_anchors.clear()
        self.provisional.clear()

    def _quarantine(self, frame, timestamp, reason):
        if self.quarantine is None:
            self.quarantine = Quarantine(frame, timestamp, reason,
                                         self.last_direct.index if self.last_direct else None, self.scale_model)
            if self.scale_model is not None:
                self.stats['scale_invalidations'] += 1
        self.scale_model = None
        self.in_gap = self.bootstrap_closed
        self.direct_history.clear()
        self.provisional.clear()

    def _reset_input(self, reason, sample):
        if self.metric_established:
            self._quarantine(sample.index, sample.timestamp, reason)
        self.native.reset()
        self._clear_chain()
        self.last_representative = None
        self.last_crop = None
        self.direct_history.clear()
        self.in_gap = self.bootstrap_closed
        self.stats['input_resets'] += 1

    def _crop(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        dy, dx = int(h * self.config.active_border_fraction), int(w * self.config.active_border_fraction)
        return gray[dy:h - dy, dx:w - dx]

    @staticmethod
    def _repeat_crop(sample, image):
        luminance = sample.source_luma
        source = sample.luma_source
        if luminance is None:
            # Direct in-memory clients lack source Y. Use the same documented
            # full-range fallback, preferring the original rather than rectified image.
            bgr = sample.image if sample.image is not None else image
            weights = np.array([[.0722, .7152, .2126]], dtype=np.float32)
            luminance = cv2.transform(bgr.astype(np.float32), weights) * (219. / 255.)
            source = 'bgr_bt709_full_fallback_assumed_matrix'
        h, w = luminance.shape
        # Same normalized ROI as the prior independent source-video audit.
        dy, dx = h // 18, w * 5 // 32
        return luminance[dy:h - dy, dx:w - dx], source

    def _discontinuity(self, sample, image, K):
        if self.last_input is None:
            return False
        gap = sample.timestamp - self.last_input.timestamp
        return (sample.index != self.last_input.index + 1 or not 0 < gap <= self.config.max_input_gap_sec or
                image.shape != self.last_shape or not np.array_equal(K, self.last_K))

    def _save(self, record):
        assert record.index not in self.by_frame
        self.records.append(record)
        self.by_frame[record.index] = record
        return record

    def _repeat(self, sample, previous, mae, luma_source):
        record = Record(sample, previous.generation, repeat=True, representative_frame=previous.index,
                      repeat_mae=mae, repeat_luma_source=luma_source,
                      bootstrap_pnp_calls=self.stats['bootstrap_pnp_calls'], initialization='repeat')
        self.stats['repeated_frames'] += 1
        age = sample.timestamp - previous.timestamp
        absolute_age = (sample.timestamp - previous.absolute_source_timestamp if previous.absolute_source_timestamp is not None else None)
        scale_age = None
        if previous.status == 'odometry' and previous.scale_info is not None:
            verified = self.by_frame.get(previous.scale_info['held_out_frame'])
            if verified is not None:
                scale_age = sample.timestamp - verified.timestamp
        scale_expired = previous.status == 'odometry' and (
            scale_age is None or scale_age > self.config.max_scale_age_sec)
        applicable = (previous.final is not None and age <= self.config.max_repeat_age_sec and
                      not scale_expired and (previous.status != 'odometry' or
                      (absolute_age is not None and absolute_age <= self.config.max_bridge_age_sec)))
        if applicable:
            record.status = 'localized' if previous.status == 'relocalized' else previous.status
            record.reason = 'representative_repeat'
            record.raw = previous.raw
            record.final = previous.final
            record.segment_id = previous.segment_id
            record.chain_id = previous.chain_id
            record.absolute_source_frame = previous.absolute_source_frame
            record.absolute_source_timestamp = previous.absolute_source_timestamp
            record.refs = previous.refs
        else:
            record.reason = ('repeat_scale_expired' if scale_expired else
                             'repeat_expired' if previous.final is not None else 'repeat_of_lost')
            if record.reason in ('repeat_expired', 'repeat_scale_expired'):
                self.in_gap = self.bootstrap_closed
                self.provisional.clear()
            if scale_expired and self.scale_model is not None:
                self._quarantine(sample.index, sample.timestamp, 'repeat_scale_expired')
        record.bridge = dict(representative_age_sec=age, absolute_age_sec=absolute_age,
                             scale_age_sec=scale_age)
        record.recovery['trust'] = self._trust_diagnostics(record)
        return self._save(record)

    def _anchor(self, record, mapped, refs):
        if record.chain_pose is None or record.chain_id is None:
            return None
        return ScaleAnchor(record.index, record.chain_id, record.chain_pose, mapped, self._anchor_depth(refs))

    def _scale_trial(self, anchor, earlier=()):
        """Evaluate on a private history; callers commit only after all pose gates."""
        history = tuple(self.scale_anchors) + tuple(earlier)
        previous = self.scale_model
        if anchor is None:
            return ScaleTrial(previous, history, dict(reason='no_relative_chain'))
        estimate = fit_scale(history, anchor, self.config.scale)
        if estimate is not None:
            if previous is not None:
                change = abs(estimate.scale - previous.scale) / max(estimate.scale, previous.scale)
                if change > self.config.max_scale_change_fraction:
                    return ScaleTrial(previous, history, dict(
                        reason='scale_change_incompatible', previous_scale=previous.scale,
                        previous_check=previous.diagnostics, proposed_scale=estimate.scale,
                        change_fraction=change, proposed_check=estimate.diagnostics), True)
            return ScaleTrial(estimate, history + (anchor,), dict(reason='scale_confirmed', **estimate.diagnostics))
        observable = has_observable_baseline(history, anchor, self.config.scale)
        if observable and previous is not None:
            return ScaleTrial(previous, history, dict(reason='observable_scale_disagreement',
                              previous_scale=previous.scale, previous_check=previous.diagnostics,
                              held_out_frame=anchor.frame_id), True)
        return ScaleTrial(previous, history + (anchor,), dict(
            reason='observable_scale_unconfirmed' if observable else 'insufficient_scale_baseline',
            retained_scale=previous.scale if previous is not None else None, held_out_frame=anchor.frame_id))

    def _commit_scale(self, trial):
        assert not trial.rejected
        self.scale_model = trial.model
        self.scale_anchors = deque(trial.anchors, maxlen=self.config.max_anchor_history)
        reason = trial.diagnostics['reason']
        if reason == 'scale_confirmed':
            self.stats['scale_updates'] += 1
            self.metric_established = True
        elif reason == 'observable_scale_unconfirmed':
            self.stats['scale_rejections'] += 1

    def _reject_scale(self, record, trial):
        record.scale_check = trial.diagnostics
        self.stats['scale_rejections'] += 1
        self._quarantine(record.index, record.timestamp, trial.diagnostics['reason'])
        record.scale_info = None
        record.bridge.update(allowed=False, reason='scale_quarantined')

    def _trust_diagnostics(self, record):
        trusted = self.last_direct
        dispute = self.quarantine
        return dict(last_trusted_frame=trusted.index if trusted else None,
                    last_trusted_timestamp=trusted.timestamp if trusted else None,
                    last_trusted_generation=trusted.generation if trusted else None,
                    last_trusted_chain=trusted.chain_id if trusted else None,
                    last_trusted_refs=list(trusted.refs) if trusted else [],
                    trusted_age_sec=record.timestamp - trusted.timestamp if trusted else None,
                    quarantined=dispute is not None,
                    quarantine_frame=dispute.frame if dispute else None,
                    quarantine_age_sec=record.timestamp - dispute.timestamp if dispute else None,
                    quarantine_reason=dispute.reason if dispute else None,
                    previous_model=dispute.model.diagnostics if dispute and dispute.model else None)

    def _attach_chain(self, record, previous):
        measurement = record.measurement
        if (previous is not None and measurement.relative is not None and measurement.previous_frame == previous.index
                and measurement.generation == previous.generation):
            if previous.chain_pose is None:
                self.chain_id += 1
                self._clear_chain()
                previous.chain_id = self.chain_id
                previous.chain_pose = np.eye(4)
                previous.chain_path = 0.
                previous.chain_step = 0
                if previous.direct and self.quarantine is None:
                    trial = self._scale_trial(self._anchor(previous, previous.absolute_pose, previous.refs))
                    self._commit_scale(trial)
                    previous.scale_check = trial.diagnostics
            record.chain_id = previous.chain_id
            record.chain_pose = previous.chain_pose @ measurement.relative
            record.chain_path = previous.chain_path + float(np.linalg.norm(measurement.relative[:3, 3]))
            record.chain_step = previous.chain_step + 1
        else:
            if self.metric_established and previous is not None:
                self._quarantine(record.index, record.timestamp, 'relative_chain_break')
            self.chain_id += 1
            self._clear_chain()
            self.stats['chain_breaks'] += int(previous is not None)
            if measurement.native_pose is not None:
                record.chain_id = self.chain_id
                record.chain_pose = np.eye(4)

    def _connection(self, record, model):
        anchor = self.last_direct
        if (anchor is None or model is None or record.chain_pose is None or anchor.chain_pose is None or
                anchor.chain_id != record.chain_id or model.chain_id != record.chain_id or
                anchor.generation != record.generation):
            return dict(allowed=False, reason='metric_scale_or_connected_chain_unavailable')
        verified = self.by_frame.get(model.diagnostics['held_out_frame'])
        scale_age = record.timestamp - verified.timestamp if verified is not None else None
        age = record.timestamp - anchor.timestamp
        edges = record.chain_step - anchor.chain_step
        path = model.scale * (record.chain_path - anchor.chain_path)
        allowed = (scale_age is not None and 0 <= scale_age <= self.config.max_scale_age_sec and
                   0 < age <= self.config.max_bridge_age_sec and 0 < edges <= self.config.max_bridge_edges and
                   0 <= path <= self.config.max_bridge_path_map_units)
        reason = 'ok' if allowed else ('scale_age_limit' if scale_age is None or scale_age > self.config.max_scale_age_sec else 'bridge_limit')
        return dict(allowed=allowed, reason=reason, age_sec=age, edges=edges,
                    path_map_units=path, scale=model.scale, anchor_frame=anchor.index, scale_age_sec=scale_age)

    def _metric_prediction(self, record):
        model = self.scale_model
        if self.quarantine is not None:
            record.bridge = dict(allowed=False, reason='scale_quarantined',
                                 previous_connection=self._connection(record, self.quarantine.model))
            return None
        record.bridge = self._connection(record, model)
        if not record.bridge['allowed']:
            if model is not None:
                self._quarantine(record.index, record.timestamp, record.bridge['reason'])
            return None
        record.scale_info = copy.deepcopy(model.diagnostics)
        relative = np.linalg.inv(self.last_direct.chain_pose) @ record.chain_pose
        return self.last_direct.final @ scaled_relative(relative, model.scale)

    @staticmethod
    def _as_pose(matrix):
        return PoseEstimate.from_camera_pose(matrix[:3, 3], matrix[:3, :3], 'prediction')

    def _prior(self, record, metric_prediction):
        if self.quarantine is not None:
            previous = self.quarantine.model
            if self._connection(record, previous)['allowed']:
                relative = np.linalg.inv(self.last_direct.chain_pose) @ record.chain_pose
                guess = self.last_direct.final @ scaled_relative(relative, previous.scale)
                return self._as_pose(guess), self.last_direct.refs, 'quarantined_relative_search_prior'
            if self.last_direct is not None:
                return self._as_pose(self.last_direct.final), self.last_direct.refs, 'quarantined_map_search_prior'
        if self.provisional:
            provisional = self.provisional[-1]
            if (self.scale_model is not None and record.chain_id == provisional.record.chain_id and
                    record.chain_pose is not None and provisional.record.chain_pose is not None):
                relative = np.linalg.inv(provisional.record.chain_pose) @ record.chain_pose
                guess = provisional.pose @ scaled_relative(relative, self.scale_model.scale)
                return self._as_pose(guess), provisional.refs, 'provisional_relative_prior'
            return self._as_pose(provisional.pose), provisional.refs, 'provisional_prior'
        if metric_prediction is not None:
            return self._as_pose(metric_prediction), self.last_direct.refs, 'droid_relative_prior'
        if self.last_direct is None:
            return None, (), 'no_prior'
        if not self.in_gap and len(self.direct_history) == 2:
            older, current = self.direct_history
            dt = current.timestamp - older.timestamp
            if dt > 0:
                ratio = .5 * min(2., (record.timestamp - current.timestamp) / dt)
                guess = current.final.copy()
                guess[:3, 3] += ratio * (current.final[:3, 3] - older.final[:3, 3])
                step = Rotation.from_matrix(older.final[:3, :3].T @ current.final[:3, :3]).as_rotvec()
                guess[:3, :3] = guess[:3, :3] @ Rotation.from_rotvec(ratio * step).as_matrix()
                return self._as_pose(guess), current.refs, 'constant_velocity_prior'
        return self._as_pose(self.last_direct.final), self.last_direct.refs, 'previous_map_prior'

    def _find_candidate(self, record, image, K, metric_prediction):
        if not self.bootstrap_closed:
            self.stats['bootstrap_pnp_calls'] += 1
            record.initialization = 'bootstrap_sift_pnp'
            seed, reason = self.database.localize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), K, self.pose_config)
            if seed is None:
                return None, 'bootstrap_' + reason
            prior, refs = seed, tuple(map(int, np.unique(seed.reference_ids)))
            query = self.solver.prepare(image, K)
            candidate, reason, attempt = self.search._search(query, prior, refs, False)
            record.attempts.append(attempt)
            return candidate, reason
        query = self.solver.prepare(image, K)
        prior, refs, source = self._prior(record, metric_prediction)
        record.initialization = source
        # On a newly lost segment, compare the available hypotheses globally.
        expanded = self.in_gap and (not self.provisional or self.quarantine is not None or self.scale_model is None)
        candidate, reason, attempt = self.search._search(query, prior, refs, expanded)
        record.attempts.append(attempt)
        if expanded:
            record.initialization = 'global_recovery' if self.quarantine is None else source + '_expanded'
            self.last_global_check = record.index
        elif candidate is None and reason != 'ambiguous_place':
            candidate, reason, attempt = self.search._search(query, prior, refs, True)
            record.attempts.append(attempt)
            record.initialization = 'global_recovery'
            self.last_global_check = record.index
        elif (candidate is not None and not self.in_gap and self.last_global_check is not None and
              record.index - self.last_global_check >= self.config.periodic_check_interval):
            self.stats['periodic_checks'] += 1
            record.initialization = 'periodic_check'
            self.last_global_check = record.index
            check, reason, attempt = self.search._search(query, candidate.pose, tuple(candidate.diagnostics['reference_ids']), True)
            record.attempts.append(attempt)
            if check is not None and self.search._agree(candidate, check):
                candidate, reason = check, 'periodic_check'
            else:
                candidate = None
                reason = 'periodic_check_pose_conflict' if check is not None else reason
                key = 'periodic_conflicts' if reason in ('ambiguous_place', 'periodic_check_pose_conflict') else 'periodic_unconfirmed'
                self.stats[key] += 1
        return candidate, reason

    def _agreement(self, a, b, depth, bridge=False):
        dist, angle = pose_difference(a, b)
        limit = min(depth * (self.config.bridge_agreement_depth_fraction if bridge else self.config.map_agreement_depth_fraction),
                  self.config.bridge_agreement_max_position if bridge else self.config.map_agreement_max_position)
        angular = self.config.bridge_agreement_angle_deg if bridge else self.config.map_agreement_angle_deg
        return dict(agrees=dist <= limit and angle <= angular, position_error=dist, angle_error_deg=angle,
                    position_limit=limit, angle_limit_deg=angular)

    def _expire_provisional(self, record):
        while self.provisional and (
            record.timestamp - self.provisional[0].record.timestamp > self.config.max_provisional_age_sec
            or self.provisional[0].record.chain_id != record.chain_id
        ):
            self.provisional.popleft()
            self.stats['provisional_expired'] += 1

    def _movement(self, first, first_pose, second, second_pose, scale):
        """Check both the vector of the measured baseline and relative rotation."""
        native_relative = np.linalg.inv(first.chain_pose) @ second.chain_pose
        expected = first_pose @ scaled_relative(native_relative, scale)
        measured = expected[:3, 3] - first_pose[:3, 3]
        observed = second_pose[:3, 3] - first_pose[:3, 3]
        length = float(np.linalg.norm(measured))
        observed_length = float(np.linalg.norm(observed))
        error, angle = pose_difference(expected, second_pose)
        resolution = self.config.motion_resolution_map_units
        limit = min(self.config.map_agreement_max_position,
                    resolution + self.config.motion_relative_error * length)
        resolved = min(length, observed_length) >= 2. * resolution
        cosine = float(measured @ observed / (length * observed_length)) if resolved else None
        direction_ok = not resolved or cosine >= self.config.motion_direction_cosine
        return dict(agrees=error <= limit and angle <= self.config.map_agreement_angle_deg and direction_ok,
                    from_frame=first.index, to_frame=second.index, scale=scale,
                    native_relative_translation=native_relative[:3, 3].tolist(),
                    predicted_map_translation=measured.tolist(), observed_map_translation=observed.tolist(),
                    predicted_length=length, observed_length=observed_length,
                    position_error=error, position_limit=limit, angle_error_deg=angle,
                    angle_limit_deg=self.config.map_agreement_angle_deg, direction_cosine=cosine,
                    direction_resolved=resolved, direction_limit=self.config.motion_direction_cosine)

    def _quarantine_recovery_trial(self, record, confirmed, estimate):
        """An internally consistent new scale cannot relocate a connected old anchor."""
        previous = self.quarantine.model if self.quarantine is not None else None
        connection = self._connection(record, previous)
        checks = []
        if connection['allowed']:
            # Both gauges must be consistent with the last trusted location
            # while the old measurement interval remains observable and fresh.
            for p in confirmed:
                for model in (previous, estimate):
                    checks.append(self._movement(self.last_direct, self.last_direct.final,
                                                 p.record, p.pose, model.scale))
        for first, second in zip(confirmed, confirmed[1:]):
            checks.append(self._movement(first.record, first.pose, second.record, second.pose, estimate.scale))
        record.recovery.update(prior_connection=connection, motion_checks=checks,
                               proposed_model=estimate.diagnostics,
                               requires_independent_segment=not connection['allowed'])
        if not all(check['agrees'] for check in checks):
            record.scale_check = dict(reason='recovery_prior_motion_conflict', proposed_check=estimate.diagnostics)
            record.recovery['reason'] = 'recovery_prior_motion_conflict'
            self.stats['provisional_conflicts'] += 1
            self.provisional.clear()
            return None
        # All recovered observations were evaluated with expanded search. The
        # former committed history remains frozen until this complete trial wins.
        anchors = tuple(p.anchor for p in confirmed)
        return ScaleTrial(estimate, anchors, dict(reason='scale_confirmed', **estimate.diagnostics))

    def _check_provisional(self, record, candidate, metric_prediction):
        mapped = pose_matrix(candidate.pose)
        refs = tuple(candidate.diagnostics['reference_ids'])
        anchor = self._anchor(record, mapped, refs)
        model = self.scale_model
        if metric_prediction is not None:
            agreement = self._movement(self.last_direct, self.last_direct.final, record, mapped, model.scale)
            geometry = self._agreement(metric_prediction, mapped, self._anchor_depth(refs), bridge=True)
            record.recovery['bridge_agreement'] = geometry
            record.recovery['bridge_motion_agreement'] = agreement
            if not agreement['agrees'] or not geometry['agrees']:
                self.stats['provisional_conflicts'] += 1
                self.provisional.clear()
                record.recovery['reason'] = 'recovery_bridge_conflict'
                return None
        self._expire_provisional(record)
        prior_model = self.quarantine.model if self.quarantine is not None else model
        connection = self._connection(record, prior_model)
        connected = connection['allowed']
        record.recovery['prior_connection'] = connection
        if self.provisional and self.provisional[-1].connected_to_trusted != connected:
            # A hypothesis assembled while the previous place was still
            # testable cannot become an independent new place merely by ageing.
            self.stats['provisional_expired'] += len(self.provisional)
            self.provisional.clear()
            record.recovery['connection_transition'] = 'provisional_history_expired'
        newest = Provisional(record, anchor, mapped, refs, candidate, connected)
        self.stats['provisional_observations'] += 1
        record.recovery.update(provisional=True, reason='awaiting_distinct_confirmation')
        if anchor is None:
            self.provisional.clear()
            record.recovery['reason'] = 'recovery_no_relative_chain'
            return None
        if model is not None and model.chain_id == record.chain_id and self.provisional:
            first = self.provisional[-1]
            if first.anchor is not None and first.record.index != record.index:
                agreement = self._movement(first.record, first.pose, record, mapped, model.scale)
                relative = np.linalg.inv(first.anchor.odometry) @ anchor.odometry
                expected = first.pose @ scaled_relative(relative, model.scale)
                geometry = self._agreement(expected, mapped, self._anchor_depth(refs))
                record.recovery['pair_agreement'] = geometry
                record.recovery['pair_motion_agreement'] = agreement
                if agreement['agrees'] and geometry['agrees']:
                    trial = self._scale_trial(anchor, (first.anchor,))
                    if trial.rejected:
                        self._reject_scale(record, trial)
                        record.recovery['reason'] = trial.diagnostics['reason']
                        return None
                    return [first, newest], trial
                self.stats['provisional_conflicts'] += 1
                self.provisional.clear()
                record.recovery['reason'] = 'provisional_relative_conflict'
        elif model is None and len(self.provisional) >= 2:
            earlier = [p.anchor for p in self.provisional if p.anchor is not None]
            estimate = fit_scale(earlier, anchor, self.config.scale)
            if estimate is not None:
                confirmed = [p for p in self.provisional if p.record.index in estimate.diagnostics['fit_frames']] + [newest]
                # Reject shifted clusters even if the new fit/held-out scale is perfect.
                trial = self._quarantine_recovery_trial(record, confirmed, estimate)
                if trial is not None:
                    return confirmed, trial
                return None
            record.recovery['reason'] = 'provisional_scale_unconfirmed'
        self.provisional.append(newest)
        return None

    def _try_graph(self, record, confirmed, old_direct, scale_before):
        if old_direct is None or scale_before is None or old_direct.chain_id != record.chain_id or scale_before.chain_id != record.chain_id:
            event = dict(accepted=False, reason='no_connected_metric_window', return_frame=record.index)
        else:
            nodes = [r for r in self.window if old_direct.index <= r.index < record.index] + [record]
            if not nodes or nodes[0] is not old_direct or any(r.final is None or r.chain_id != record.chain_id for r in nodes):
                event = dict(accepted=False, reason='window_raw_chain_incomplete', return_frame=record.index)
            else:
                raw = {r.index:r.final.copy() for r in nodes}
                edges = []
                for prev, cur in zip(nodes, nodes[1:]):
                    if cur.measurement.relative is not None and cur.measurement.previous_frame == prev.index:
                        edges.append((prev.index, cur.index, cur.measurement.relative))
                anchors = {old_direct.index:old_direct.final.copy()}
                anchors.update({p.record.index:p.pose for p in confirmed if p.record.index in raw})
                result = refine_graph(raw, edges, anchors, scale_before.scale, self.config.graph)
                event = dict(result.diagnostics, return_frame=record.index, generation=record.generation, chain_id=record.chain_id,
                           fixed_continuity_frame=old_direct.index, fixed_continuity_pose=pose_vector(old_direct.final),
                           fixed_anchor_raw_map_observation=pose_vector(old_direct.absolute_pose))
                if result.poses:
                    for r in nodes:
                        r.final = result.poses[r.index].copy()
                        if r.index != old_direct.index:r.correction_id = len(self.graph_events)
                    self.stats['graph_accepted'] += 1
        self.stats['graph_attempts'] += 1
        self.graph_events.append(event)
        record.recovery['graph_event_id'] = len(self.graph_events) - 1

    def _accept(self, record, candidate, recovery, scale_before, trial):
        # No trusted pose, model, anchor history or graph state is changed before
        # the caller has accepted the complete scale and movement trial.
        assert not trial.rejected
        old_direct = self.last_direct
        mapped = pose_matrix(candidate.pose)
        refs = tuple(candidate.diagnostics['reference_ids'])
        record.raw = record.final = mapped.copy()
        record.absolute_pose = mapped.copy()
        record.absolute_source_frame = record.index
        record.absolute_source_timestamp = record.timestamp
        record.refs = refs
        record.direct = True
        record.status = 'relocalized' if recovery else 'localized'
        record.reason = 'recovery_confirmed' if recovery else 'ok'
        if not self.bootstrap_closed:
            self.bootstrap_closed = True
            self.database = None
            self.search.database = None
            self.stats['bootstrap_confirmed_frame'] = record.index
            self.last_global_check = record.index
        if recovery:
            record.recovery.update(confirmed=True, provisional=False, reason='confirmed', confirmed_frames=[p.record.index for p in recovery],
                                   first_frame=recovery[0].record.index, confirmation_frame=record.index,
                                   delay_sec=record.timestamp - recovery[0].record.timestamp)
            self.stats['confirmed_recoveries'] += 1
            self._try_graph(record, recovery, old_direct, scale_before)
            self.direct_history.clear()
        self._commit_scale(trial)
        record.scale_check = trial.diagnostics
        record.scale_info = (copy.deepcopy(self.scale_model.diagnostics) if self.scale_model is not None else None)
        self.last_direct = record
        self.direct_history.append(record)
        self.in_gap = False
        self.quarantine = None
        self.provisional.clear()

    def process(self, sample, image, K):
        gap = self._discontinuity(sample, image, K)
        crop, luma_source = self._repeat_crop(sample, image)
        if self.last_crop is not None and crop.shape != self.last_crop.shape:
            gap = True
        if gap:
            self._reset_input('input_discontinuity', sample)
        compact = replace(sample, image=None, source_luma=None)
        self.last_input, self.last_shape, self.last_K = compact, image.shape, K.copy()
        previous = self.last_representative
        mae = float(cv2.norm(crop, self.last_crop, cv2.NORM_L1) / crop.size) if self.last_crop is not None else None
        if previous is not None and mae is not None and mae < self.config.repeat_mae:
            return self._repeat(compact, previous, mae, luma_source)
        if previous is not None and sample.timestamp - previous.timestamp > self.config.max_input_gap_sec:
            self._reset_input('distinct_measurement_gap', sample)
            previous = None
        self.stats['distinct_frames'] += 1
        blank_crop = self._crop(image)
        blank = bool(np.std(blank_crop) < self.config.blank_std or np.mean(blank_crop) < self.config.blank_mean)
        if blank:
            self.native.reset()
            measurement = RelativeMeasurement(sample.index, self.native.generation, None, None, None,
                                            dict(accepted=False, reason='blank_query'))
            self.stats['blank_frames'] += 1
        else:
            measurement = self.native.measure(sample.index, image, K)
        record = Record(compact, measurement.generation, representative_frame=sample.index,
                      measurement=measurement, repeat_mae=mae, repeat_luma_source=luma_source)
        self._attach_chain(record, previous)
        self.last_representative = record
        self.last_crop = crop.copy()
        record.recovery['trust_before'] = self._trust_diagnostics(record)
        if blank:
            record.reason = 'blank_query'
            self.in_gap = self.bootstrap_closed
            self.direct_history.clear()
            self.provisional.clear()
        else:
            self._expire_provisional(record)
            metric_prediction = self._metric_prediction(record)
            scale_before = self.scale_model
            candidate, reason = self._find_candidate(record, image, K, metric_prediction)
            record.candidate = candidate
            record.bootstrap_pnp_calls = self.stats['bootstrap_pnp_calls']
            if candidate is not None:
                mapped = pose_matrix(candidate.pose)
                record.absolute_pose = mapped.copy()
                if not self.in_gap:
                    trial = self._scale_trial(self._anchor(record, mapped, candidate.diagnostics['reference_ids']))
                    record.scale_check = trial.diagnostics
                    agreement = None
                    geometry = None
                    if self.bootstrap_closed and metric_prediction is not None:
                        agreement = self._movement(self.last_direct, self.last_direct.final, record, mapped, scale_before.scale)
                        geometry = self._agreement(metric_prediction, mapped, self._anchor_depth(candidate.diagnostics['reference_ids']))
                        record.recovery['map_relative_agreement'] = geometry
                        record.recovery['map_motion_agreement'] = agreement
                    if trial.rejected:
                        self._reject_scale(record, trial)
                        reason = trial.diagnostics['reason']
                    elif agreement is not None and (not agreement['agrees'] or not geometry['agrees']):
                        self.in_gap = True
                        self.stats['map_relative_conflicts'] += 1
                        reason = 'map_relative_conflict'
                    else:
                        self._accept(record, candidate, None, scale_before, trial)
                else:
                    recovery = self._check_provisional(record, candidate, metric_prediction)
                    if recovery is not None:
                        confirmed, trial = recovery
                        self._accept(record, candidate, confirmed, scale_before, trial)
                    else:
                        reason = record.recovery.get('reason', 'awaiting_distinct_confirmation')
            if not record.direct:
                self.in_gap = self.bootstrap_closed
                self.direct_history.clear()
                if candidate is None and reason in ('ambiguous_place', 'periodic_check_pose_conflict'):
                    self.provisional.clear()
                    self.stats['map_ambiguous_frames'] += 1
                record.reason = reason
                if metric_prediction is not None and self.quarantine is None:
                    record.status = 'odometry'
                    record.raw = record.final = metric_prediction.copy()
                    record.absolute_source_frame = self.last_direct.index
                    record.absolute_source_timestamp = self.last_direct.timestamp
                    record.refs = self.last_direct.refs
                    self.stats['bridge_distinct_frames'] += 1
        record.recovery['trust'] = self._trust_diagnostics(record)
        record.bootstrap_pnp_calls = self.stats['bootstrap_pnp_calls']
        if record.final is not None:
            last = self.records[-1] if self.records else None
            recovered_without_graph = (record.status == 'relocalized' and
                not self.graph_events[record.recovery['graph_event_id']]['accepted'])
            if (last is None or last.status == 'lost' or last.generation != record.generation or gap
                    or recovered_without_graph):
                self.segment_id += 1
            record.segment_id = self.segment_id
        self.window.append(record)
        return self._save(record)

    def finish(self):
        if self.provisional:
            self.stats['provisional_expired'] += len(self.provisional)
            self.provisional.clear()
        return self.records

    def summary(self):
        search_stats = {key: self.search.stats[key] for key in ('local_searches', 'global_searches')}
        return dict(self.stats, map_search=search_stats, native=self.native.stats,
                    relative_quality=self.native.edge_stats, solver=self.solver.stats)
