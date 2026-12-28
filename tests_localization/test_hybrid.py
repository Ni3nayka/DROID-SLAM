"""Independent camera geometry and causal hybrid-tracker contracts (T2–T4)."""

import csv
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from localization.hybrid import HybridTracker
from localization.hybrid_alignment import Anchor, fit_alignment
from localization.live_matcher import MatchResult
from localization.live_output import LiveWriter
from localization.live_source import CapturedFrame
from localization.pose import PoseEstimate
from localization.realtime import LiveConfig, SpatialSearchConfig, pose_message
from localization.video import VideoSample


A = np.array([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
B = np.array([4., -3, 8])
S = 2.5
EPOCH = 1700000000000000001
DT = 100000000
K = np.array([[120., 0., 32.], [0., 125., 24.], [0., 0., 1.]])
BGR = np.zeros((48, 64, 3), dtype=np.uint8)
CENTERS = [(0, 0, 0), (1, 0, 0), (1, 0, 1), (.5, 1, 2)]


def transform(index, center=None):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('xyz', [.15 * index, -.2 * index, .03 * index]).as_matrix()
    matrix[:3, 3] = CENTERS[index] if center is None and index < 4 else (center if center is not None else (index, 1, 2))
    return matrix


def map_measurement(index, *, center=None, rotation=None):
    # Construct independent map→camera Rodrigues/translation and non-empty support.
    odom = transform(index)
    c = S * A @ odom[:3, 3] + B if center is None else np.asarray(center)
    r = A @ odom[:3, :3] if rotation is None else rotation
    return PoseEstimate(cv2.Rodrigues(r.T)[0], -r.T @ c.reshape(3, 1),
                        np.tile(c + [0, 0, 5], (50, 1)), np.zeros((50, 2)),
                        np.arange(50), np.zeros(50, dtype=int), 55, .4, .1)


def anchor(index, odometry=None, center=None, rotation=None):
    odometry = transform(index) if odometry is None else odometry
    center = S * A @ odometry[:3, 3] + B if center is None else np.asarray(center, dtype=float)
    rotation = A @ odometry[:3, :3] if rotation is None else rotation
    return Anchor(index, EPOCH + index * DT, odometry, center, rotation,
                  5., np.array([0]), 'map_global', .4)


def test_exact_6dof_and_three_independent_anchors():
    first, second, third = [anchor(i) for i in range(3)]
    assert fit_alignment([first], second) is None
    result = fit_alignment([first, second], third)
    np.testing.assert_allclose(result.scale, 2.5, atol=1e-5)
    c, r = result.transform(transform(3))
    np.testing.assert_allclose(c, [1.5, -1.75, 13.], atol=1e-5)
    # Oracle explicitly rotates optical axes in map by +90° about Z.
    expected_r = A @ transform(3)[:3, :3]
    np.testing.assert_allclose(r, expected_r, atol=1e-5)
    p = PoseEstimate.from_camera_pose(c, r, 'droid_odometry')
    assert np.abs(np.dot(p.quaternion, Rotation.from_matrix(expected_r).as_quat())) > 1-1e-10
    np.testing.assert_allclose(p.center, c, atol=1e-5)


def test_unobservable_reversed_and_outliers():
    static = [anchor(i, transform(i, (0, 0, 0))) for i in range(3)]
    assert fit_alignment(static[:2], static[2]) is None
    tiny = [anchor(i, transform(i, (1e-6 * i, 0, 0))) for i in range(3)]
    assert fit_alignment(tiny[:2], tiny[2]) is None
    opposite = [anchor(i, center=B - S * A @ transform(i)[:3, 3]) for i in range(3)]
    assert fit_alignment(opposite[:2], opposite[2]) is None
    first, second = anchor(0), anchor(1)
    assert fit_alignment([first, second], anchor(2, center=[100., 100, 100])) is None
    other_rotation = Rotation.from_euler('x', 90, degrees=True).as_matrix() @ anchor(2).rotation
    assert fit_alignment([first, second], anchor(2, rotation=other_rotation)) is None
    recovered = fit_alignment([first, second], anchor(2))
    assert recovered is not None


class FakeOdometry:
    def __init__(self):
        self.generation = 0
        self.stats = {'track_calls': 0}
        self.reset_calls = 0
        self.no_pose = False
        self.during_track = lambda: None

    def reset(self):
        self.generation += 1
        self.reset_calls += 1

    def track(self, frame_id, bgr, K):
        assert bgr.shape[-1] == 3
        self.stats['track_calls'] += 1
        self.during_track()
        return None if self.no_pose else transform(frame_id)


class FakeMatcher:
    info = {'reference_ids': [0, 1], 'first_center': B.tolist(), 'map_sha256': 'fixture', 'keyframes': 2}

    def __init__(self, *args, **kwargs):
        self.busy = False
        self.requests = []
        self.result = None
        self.process = SimpleNamespace(is_alive=lambda: True)

    def submit(self, request):
        self.requests.append(request)
        self.busy = True
        return True

    def poll(self):
        result, self.result = self.result, None
        if result is not None:
            self.busy = False
        return result

    def match(self, pose=None):
        req = self.requests[-1]
        self.result = MatchResult(req, pose if pose is not None else map_measurement(req.frame_id), 'ok', 5.)

    def start(self):
        return self.info

    def close(self):
        pass


class Scenario:
    def __init__(self, config=None, search=None):
        self.now = 10.
        self.matcher = FakeMatcher()
        self.native = FakeOdometry()
        self.config = config or LiveConfig(refresh_seconds=.4, history_seconds=2., max_frame_age=.2,
                                           max_tracking_gap=.25, verification_seconds=1.)
        self.tracker = HybridTracker(self.matcher, self.native, self.config, clock=lambda: self.now, search=search)

    def step(self, index, stamp_ns=None, wall_step=.1, K=K):
        self.now += wall_step
        stamp = EPOCH + index * DT if stamp_ns is None else stamp_ns
        return self.tracker.process_frame(index, BGR, K, self.now, stamp)

    def aligned(self):
        for i in range(3):
            assert self.step(i)[0] is None
            self.matcher.match()
        p, status, _ = self.step(3)
        assert p is not None and status == 'localized'
        return p


def test_delayed_pnp_uses_matching_frame_and_current_pose():
    s = Scenario()
    p = s.aligned()
    np.testing.assert_allclose(p.center, [1.5, -1.75, 13.])
    assert p.method == 'droid_odometry' and p.matches == 0
    assert s.tracker.diagnostics()['anchor_frame_id'] == 2
    assert s.tracker.diagnostics()['anchor_stamp_ns'] == EPOCH + 2 * DT
    for i in (4, 5):
        p, _, _ = s.step(i, wall_step=.02)
        np.testing.assert_allclose(p.center, S * A @ transform(i)[:3, 3] + B)
        assert s.tracker.diagnostics()['anchor_frame_id'] == 2
    s.step(6, wall_step=.5)
    assert s.matcher.busy
    next_anchor = s.matcher.requests[-1].frame_id
    s.matcher.match()
    p, _, _ = s.step(7)
    assert p is not None and s.tracker.diagnostics()['anchor_frame_id'] == next_anchor
    assert s.tracker.stats['accepted_matches'] == 2


def test_history_generation_and_clock_reset():
    s = Scenario(search=SpatialSearchConfig(initial_radius=100., tracking_radius=100., max_speed=10.))
    s.aligned()
    s.step(4, wall_step=.5)
    s.matcher.match()
    old_generation = s.tracker.generation
    p, _, _ = s.step(5, stamp_ns=EPOCH - 100, wall_step=.1)
    assert p is None and s.tracker.generation > old_generation
    assert s.tracker.trusted_center is None
    assert s.tracker.initial_started == EPOCH - 100
    assert s.tracker.stats['expired_results'] == 1
    assert s.tracker.diagnostics()['anchor_frame_id'] is None
    generation = s.tracker.generation
    assert s.step(6, stamp_ns=EPOCH, K=K * 2)[0] is None
    assert s.tracker.generation > generation
    assert s.native.reset_calls == 2


def test_late_history_and_source_gap_are_separate_from_wall_cadence():
    s = Scenario(replace(Scenario().config, history_seconds=.15))
    s.step(0)
    s.matcher.match()
    assert s.step(1, wall_step=.5)[0] is None
    assert s.tracker.stats['expired_results'] == 1
    assert s.native.reset_calls == 0  # .1 s source time, .5 s delivery
    s.step(2, stamp_ns=EPOCH + 10 * DT)
    assert s.native.reset_calls == 1


def test_expired_verification_requires_new_opores_and_recovers():
    s = Scenario(replace(Scenario().config, verification_seconds=.5))
    s.aligned()
    for i in range(4, 9):
        p, _, _ = s.step(i)
    assert p is None and s.tracker.anchor is None
    assert s.native.reset_calls == 0
    s.matcher.match()  # obsolete before verification loss
    assert s.step(9)[0] is None
    for i in range(10, 13):
        s.matcher.match()
        p, status, _ = s.step(i)
    assert p is not None and status == 'relocalized'


def test_an_inconsistent_map_cannot_snap_current_pose():
    s = Scenario()
    s.aligned()
    s.step(4, wall_step=.5)
    s.matcher.match(map_measurement(s.matcher.requests[-1].frame_id, center=[50., 50., 50.]))
    p, _, reason = s.step(5)
    assert p is None and reason == 'map_pose_conflict'
    assert s.tracker.anchor is None and s.tracker.stats['conflicts'] == 1
    assert s.native.reset_calls == 0


def test_warmup_and_processing_deadline_do_not_reset_continuity():
    s = Scenario()
    s.native.no_pose = True
    s.native.during_track = lambda: setattr(s, 'now', s.now + 1.)
    p, _, reason = s.step(0)
    assert p is None and reason == 'processing_deadline_exceeded'
    assert s.native.reset_calls == 0 and s.tracker.state == 'STALE'
    s.tracker.mark_stale()
    s.native.no_pose = False
    s.native.during_track = lambda: None
    for i in range(1, 4):
        assert s.step(i)[0] is None
        s.matcher.match()
    assert s.step(4)[0] is not None
    s.native.during_track = lambda: setattr(s, 'now', s.now + 1.)
    assert s.step(5)[0] is None
    s.native.during_track = lambda: None
    assert s.step(6)[0] is not None
    assert s.native.reset_calls == 0


def test_late_compute_can_support_map_alignment_but_never_publish():
    s = Scenario()
    s.native.during_track = lambda: setattr(s, 'now', s.now + .25)
    for i in range(3):
        p, status, reason = s.step(i)
        assert p is None and status == 'lost' and reason == 'processing_deadline_exceeded'
        s.matcher.match()
    p, status, reason = s.step(3)
    assert p is None and status == 'lost' and reason == 'processing_deadline_exceeded'
    assert s.tracker.diagnostics()['anchor_frame_id'] == 2
    assert s.tracker.stats['accepted_matches'] == 1
    assert s.native.reset_calls == 0
    s.native.during_track = lambda: None
    p, _, _ = s.step(4)
    assert p is not None and s.tracker.diagnostics()['anchor_frame_id'] == 2


def test_native_generation_change_cancels_pending_anchor():
    s = Scenario()
    s.aligned()
    s.step(4, wall_step=.5)
    s.matcher.match()
    s.native.generation += 1
    assert s.step(5)[0] is None
    assert s.tracker.anchor is None and s.tracker.stats['expired_results'] == 1


def test_writer_has_no_fake_pnp_measurements(tmp_path):
    s = Scenario()
    pose = s.aligned()
    sample = VideoSample(3, .3, 3, '1/10', 'pts', None, 0)
    packet = pose_message(sample, pose, s.tracker.state, 'ok', 10., 10.1, 1., .2)
    packet.update(s.tracker.diagnostics())
    writer = LiveWriter(tmp_path, {})
    writer.append(sample, pose, 'localized', 'ok', packet)
    report = writer.close(True, None, {})
    row = json.loads((tmp_path / 'poses.jsonl').read_text())
    assert row['matches'] == row['inliers'] == 0 and row['reprojection_error_px'] is None
    assert row['anchor_reprojection_error_px'] == .4
    csv_row = next(csv.DictReader((tmp_path / 'trajectory.csv').open()))
    assert csv_row['inliers'] == csv_row['matches'] == '0'
    assert csv_row['reprojection_error_px'] == ''
    assert report['median_reprojection_error_px'] is None and report['median_inliers'] is None


def test_direct_live_real_writer_and_source_contract(tmp_path):
    import live_localize
    import localization.droid_odometry as native_module

    class ImmediateMatcher(FakeMatcher):
        def poll(self):
            if self.busy:
                self.match()
            return super().poll()

    class Source:
        def __init__(self, **kwargs):
            self.metadata = {'kind': 'paced_video', 'captured_frames': 0}
            self.done = threading.Event()
            self.error = None
            self.slot = SimpleNamespace(take=self.take, dropped=0)

        def start(self): pass
        def close(self): pass

        def take(self, timeout):
            index = self.metadata['captured_frames']
            if index == 6:
                self.done.set()
                return None
            self.metadata['captured_frames'] += 1
            return CapturedFrame(VideoSample(index, index / 10, index, '1/10', 'pts', BGR, 0), time.monotonic())

    calib = tmp_path / 'calib.txt'
    calib.write_text('120 125 32 24\n')
    args = live_localize.parse_args(['--tracking-backend', 'hybrid', '--map', 'fixture.pth', '--video', 'fixture.mp4',
        '--calib', str(calib), '--output', str(tmp_path / 'out'), '--pixels', '3072', '--max-frame-age', '1'])
    native = FakeOdometry()
    with patch('live_localize.BackgroundMatcher', ImmediateMatcher), patch('live_localize.LiveSource', Source), \
            patch.object(native_module, 'NativeDroidOdometry', return_value=native):
        report = live_localize.run(args)
    packets = [json.loads(line) for line in (tmp_path / 'out' / 'poses.jsonl').read_text().splitlines()]
    good = [p for p in packets if p['valid']]
    assert len(good) >= 2 and good[0]['frame_index'] == 3
    assert good[0]['source_stamp_ns'] == 300000000 and good[0]['anchor_stamp_ns'] == 200000000
    assert native.stats['track_calls'] == 6 and report['completed']
