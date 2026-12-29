"""CPU state-machine and window/export contracts for fixed-map localization."""

from collections import deque
from dataclasses import dataclass
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from localization.fixed_map_tracker import FixedMapTracker, FixedMapTrackerConfig
from localization.pose import PoseConfig, PoseEstimate
from localization.video import VideoSample


# Small backend double implements exactly the public solver contract, without
# loading CUDA or the DROID model. Geometry itself is tested in P4a/P5.
@dataclass(frozen=True)
class Candidate:
    pose: PoseEstimate | None
    score: float
    diagnostics: dict


IMAGE = np.zeros((32, 48, 3), dtype=np.uint8)
K = np.array([[30., 0, 24.], [0, 31., 16.], [0, 0, 1.]])


def pose(x, degrees=0, method="droid_fixed_map"):
    rotation = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
    return PoseEstimate.from_camera_pose([x, 0., 0.], rotation, method)


def candidate(x, score=1., degrees=0):
    return Candidate(pose(x, degrees), score,
                     {"reason": "ok", "reference_ids": [1, 2], "dense_observations": 250,
                      "coverage": .4, "median_residual_px": .7})


def reject(reason="insufficient_dense_support"):
    return Candidate(None, 0., {"reason": reason, "reference_ids": [1]})


def seed(x=20.):
    result = pose(x, method="matching")
    result.reference_ids = np.array([3, 5, 5])
    return result


class Solver:
    parameters = {"test_backend": True}

    def __init__(self, outcomes, refine=True):
        self.outcomes = deque(outcomes)
        self.calls = []
        self.prepared = []
        self.windows = []
        self.stats = {"calls": 0}
        self.refine = refine

    def prepare(self, image, K):
        self.prepared.append((image, K))
        return len(self.prepared)

    def localize(self, query, prior, reference_ids=(), global_search=False):
        self.calls.append((query, prior, reference_ids, global_search))
        self.stats["calls"] += 1
        return self.outcomes.popleft()

    def refine_window(self, previous_query, previous, current_query, current):
        self.windows.append((previous_query, current_query))
        if not self.refine:
            return previous, current, {"accepted": False, "reason": "weak_temporal_factor", "temporal_edges": 1}
        return (candidate(previous.pose.center[0] + .1), candidate(current.pose.center[0] + .2),
                {"accepted": True, "reason": "ok", "temporal_edges": 1})


def scenario(outcomes, seeds=None, *, window_size=1, refine=True, periodic_interval=60):
    solver = Solver(outcomes, refine=refine)
    database = Mock()
    database.localize.side_effect = seeds if seeds is not None else [(seed(), "ok")]
    reference = SimpleNamespace(disps=np.full((3, 32, 48), .25))
    tracker = FixedMapTracker(solver, database, PoseConfig(), reference,
                              FixedMapTrackerConfig(window_size=window_size, periodic_check_interval=periodic_interval))
    return tracker, solver, database


def step(tracker, index, timestamp=None, image=None):
    image = np.full_like(IMAGE, 10 * index) if image is None else image
    sample = VideoSample(index, index / 10 if timestamp is None else timestamp,
                         index * 100 + 50, "1/1000", "pts", image, 0)
    return tracker.process(sample, image, K)


class FixedMapTrackerTests(unittest.TestCase):
    def test_seed_only_until_first_dense_confirmation_then_prediction_and_recovery(self):
        tracker, solver, database = scenario(
            [[reject()], [candidate(0, degrees=0)], [candidate(1, degrees=10)],
             [reject("empty_query")], [reject("empty_query")], [candidate(5)]],
            [(None, "too_few_features"), (seed(), "ok"), (seed(), "ok")])
        first = step(tracker, 0)[0]
        self.assertIsNone(first.pose)
        self.assertEqual(first.reason, "bootstrap_too_few_features")
        self.assertEqual(len(solver.calls), 0)
        rejected = step(tracker, 1)[0]
        self.assertIsNone(rejected.pose)  # SIFT seed is never published.
        self.assertEqual(rejected.reason, "insufficient_dense_support")
        start = step(tracker, 2)[0]
        self.assertEqual(start.status, "localized")
        self.assertEqual(start.pose.method, "droid_fixed_map")
        np.testing.assert_allclose(start.pose.center, [0., 0., 0.])
        self.assertEqual(start.pose.matches, 0)
        self.assertEqual(solver.calls[1][2], (3, 5))
        self.assertEqual(tracker.stats["bootstrap_confirmed_frame"], 2)
        database.localize.side_effect = AssertionError("PnP used after confirmation")
        moving = step(tracker, 3)[0]
        self.assertEqual(moving.initialization, "previous_pose")
        np.testing.assert_allclose(moving.pose.center, [1., 0., 0.], atol=1e-10)
        lost = step(tracker, 4)[0]
        self.assertEqual(lost.status, "lost")
        self.assertIsNone(lost.pose)
        query, predicted, reference_ids, global_search = solver.calls[3]
        self.assertFalse(global_search)
        self.assertEqual(reference_ids, (1, 2))
        np.testing.assert_allclose(predicted.center, [1.5, 0., 0.], atol=1e-10)
        np.testing.assert_allclose(predicted.rotation.T,
                                   Rotation.from_euler("z", 15., degrees=True).as_matrix(), atol=1e-10)
        self.assertTrue(solver.calls[4][3])  # expanded search on failed local attempt
        recovered = step(tracker, 5)[0]
        self.assertEqual(recovered.status, "relocalized")
        self.assertEqual(recovered.initialization, "global_recovery")
        self.assertTrue(solver.calls[-1][3])
        self.assertEqual(recovered.bootstrap_pnp_calls, 3)
        self.assertEqual(tracker.stats["bootstrap_pnp_calls"], 3)
        self.assertEqual(database.localize.call_count, 3)
        np.testing.assert_allclose(recovered.pose.center, [5., 0., 0.])

    def test_ambiguity_close_scores_and_incompatible_pose(self):
        tracker, solver, _ = scenario([[candidate(0)], [candidate(1, .9), candidate(8, 1.)],
                                       [candidate(8., .95), candidate(8.05, 1.)],
                                       [candidate(8., 1.), candidate(8., .9, degrees=50.)]])
        self.assertIsNotNone(step(tracker, 0)[0].pose)
        ambiguous = step(tracker, 1)[0]
        self.assertEqual(ambiguous.reason, "ambiguous_place")
        self.assertIsNone(ambiguous.pose)
        self.assertEqual(len(ambiguous.attempts), 1)
        recovered = step(tracker, 2)[0]
        self.assertEqual(recovered.status, "relocalized")
        np.testing.assert_allclose(recovered.pose.center, [8.05, 0, 0])
        self.assertEqual(step(tracker, 3)[0].reason, "ambiguous_place")
        self.assertEqual(tracker.stats["ambiguous_frames"], 2)
        self.assertEqual(len(solver.calls), 4)
        json.dumps(ambiguous.diagnostics(), allow_nan=False)

    def test_periodic_confirmation_rejects_stronger_incompatible_global_pose(self):
        tracker, solver, database = scenario([[candidate(0)], [candidate(1)],
                                               [candidate(2)], [candidate(2.1, 2.)],
                                               [candidate(3)], [candidate(4)], [candidate(99., 10.)],
                                               [candidate(5)]], periodic_interval=2)
        for i in range(2):
            self.assertEqual(step(tracker, i)[0].status, "localized")
        checked = step(tracker, 2)[0]
        self.assertEqual(checked.status, "localized")
        self.assertEqual(checked.initialization, "periodic_check")
        self.assertEqual(checked.reason, "periodic_check")
        self.assertTrue(solver.calls[3][3])
        np.testing.assert_allclose(solver.calls[3][1].center, [2, 0, 0])
        self.assertEqual(step(tracker, 3)[0].status, "localized")
        conflict = step(tracker, 4)[0]
        self.assertEqual(conflict.reason, "periodic_check_pose_conflict")
        self.assertIsNone(conflict.pose)
        self.assertEqual(conflict.status, "lost")
        self.assertEqual(tracker.stats["periodic_checks"], 2)
        self.assertEqual(tracker.stats["periodic_conflicts"], 1)
        self.assertEqual(step(tracker, 5)[0].status, "relocalized")
        self.assertEqual(database.localize.call_count, 1)

    def test_duplicate_frame_uses_last_pose_but_still_calls_droid(self):
        tracker, solver, _ = scenario([[candidate(0)], [candidate(1)], [candidate(1.1)], [candidate(2)]])
        step(tracker, 0)
        step(tracker, 1)
        duplicate = step(tracker, 2, image=np.full_like(IMAGE, 10))[0]
        self.assertEqual(duplicate.initialization, "previous_pose")
        self.assertEqual(duplicate.thumbnail_mae, 0.)
        np.testing.assert_allclose(solver.calls[2][1].center, [1., 0., 0.])
        np.testing.assert_allclose(duplicate.pose.center, [1.1, 0., 0.])
        moving = step(tracker, 3)[0]
        self.assertEqual(moving.initialization, "constant_velocity")
        np.testing.assert_allclose(solver.calls[3][1].center, [2.2, 0., 0.])
        self.assertEqual(len(solver.calls), 4)

    def test_group_prediction_uses_distinct_image_history_and_resets_after_loss_and_gap(self):
        tracker, solver, database = scenario([[candidate(0)], [candidate(.1)], [candidate(1)],
                                               [candidate(1.1)], [candidate(2)], [reject()], [reject()],
                                               [candidate(10)], [candidate(11)], [candidate(20)], [candidate(21)]])
        # A, A, B, B, C. The latest A and B have center .1 and 1.1;
        # B started at .2s, A at 0s, C at .4s, so damped extrapolation is .5.
        for i, intensity in enumerate([0, 0, 10, 10, 20]):
            row = step(tracker, i, image=np.full_like(IMAGE, intensity))[0]
            self.assertEqual(row.status, "localized")
        np.testing.assert_allclose(solver.calls[1][1].center, [0., 0., 0.])
        np.testing.assert_allclose(solver.calls[2][1].center, [.1, 0., 0.])
        np.testing.assert_allclose(solver.calls[3][1].center, [1., 0., 0.])
        np.testing.assert_allclose(solver.calls[4][1].center, [1.6, 0., 0.])
        self.assertEqual(row.initialization, "constant_velocity")
        self.assertEqual(len(solver.calls), 5)
        lost = step(tracker, 5)[0]
        self.assertEqual(lost.status, "lost")
        recovery = step(tracker, 6)[0]
        self.assertEqual(recovery.status, "relocalized")
        self.assertTrue(solver.calls[7][3])
        np.testing.assert_allclose(solver.calls[7][1].center, [2., 0., 0.])
        self.assertEqual(solver.calls[7][2], (1, 2))
        # The next distinct view must not extrapolate between recovery and a
        # pose from before the loss.
        after_loss = step(tracker, 7)[0]
        self.assertEqual(after_loss.initialization, "previous_pose")
        np.testing.assert_allclose(solver.calls[8][1].center, [10., 0., 0.])
        gap = step(tracker, 8, timestamp=2.)[0]
        self.assertEqual(gap.status, "relocalized")
        self.assertTrue(solver.calls[9][3])
        after_gap = step(tracker, 9, timestamp=2.1)[0]
        self.assertEqual(after_gap.initialization, "previous_pose")
        np.testing.assert_allclose(solver.calls[10][1].center, [20., 0., 0.])
        self.assertEqual(database.localize.call_count, 1)

    def test_same_frame_global_success_stays_localized_and_preserves_window(self):
        tracker, solver, database = scenario([[candidate(0)], [reject()], [candidate(.8)], [candidate(2)]],
                                               window_size=2)
        self.assertEqual(step(tracker, 0), [])
        first = step(tracker, 1)[0]
        self.assertEqual(first.status, "localized")
        second = step(tracker, 2)[0]
        self.assertEqual(second.status, "localized")
        self.assertEqual(second.initialization, "global_recovery")
        self.assertIsNone(second.window_reset_reason)
        self.assertEqual(second.temporal_edges, 2)
        self.assertEqual(solver.windows, [(1, 2), (2, 3)])
        self.assertFalse(solver.calls[1][3])
        self.assertTrue(solver.calls[2][3])
        self.assertEqual(solver.calls[2][2], (1, 2))
        self.assertFalse(solver.calls[3][3])
        self.assertEqual(database.localize.call_count, 1)
        self.assertEqual(tracker.flush()[0].status, "localized")

    def test_window_flush_lost_and_discontinuity_order_and_coupling(self):
        tracker, solver, _ = scenario([[candidate(0)], [candidate(1)], [reject()], [reject()],
                                       [candidate(3)], [candidate(4)], [candidate(5)]], window_size=2)
        self.assertEqual(step(tracker, 0), [])
        first = step(tracker, 1)
        self.assertEqual([x.sample.index for x in first], [0])
        np.testing.assert_allclose(first[0].pose.center, [.1, 0, 0])
        self.assertEqual(first[0].temporal_edges, 1)
        self.assertEqual(first[0].pose.method, "droid_fixed_map_window")
        lost = step(tracker, 2)
        self.assertEqual([x.sample.index for x in lost], [1, 2])
        self.assertIsNone(lost[1].pose)
        np.testing.assert_allclose(lost[0].pose.center, [1.2, 0, 0])
        self.assertEqual(step(tracker, 3), [])  # Window starts afresh after loss.
        after_gap = step(tracker, 4, timestamp=2.)
        self.assertEqual([x.sample.index for x in after_gap], [3])
        self.assertEqual(after_gap[0].temporal_edges, 0)
        self.assertEqual(after_gap[0].window_reset_reason, "relocalized")
        second = step(tracker, 5, timestamp=2.1)
        np.testing.assert_allclose(second[0].pose.center, [4.1, 0, 0])
        last = tracker.flush()
        rows = first + lost + after_gap + second + last
        self.assertEqual([x.sample.index for x in rows], list(range(6)))
        self.assertEqual([x.sample.pts for x in rows], [50, 150, 250, 350, 450, 550])
        self.assertEqual([x.sample.timestamp for x in rows], [0., .1, .2, .3, 2., 2.1])
        self.assertEqual(solver.windows, [(1, 2), (5, 6)])
        self.assertEqual(second[0].window_reset_reason, "discontinuity")
        self.assertEqual(tracker.stats["window_pairs_accepted"], 2)
        self.assertEqual(tracker.stats["temporal_edges"], 2)
        self.assertEqual(tracker.flush(), [])

    def test_rejected_window_falls_back_to_individual_poses(self):
        tracker, solver, _ = scenario([[candidate(0)], [candidate(1)]], window_size=2, refine=False)
        self.assertEqual(step(tracker, 0), [])
        first = step(tracker, 1)[0]
        last = tracker.flush()[0]
        self.assertEqual(first.windows[0]["reason"], "weak_temporal_factor")
        self.assertEqual(first.temporal_edges, 0)
        self.assertEqual(last.temporal_edges, 0)
        for row, x in [(first, 0.), (last, 1.)]:
            np.testing.assert_allclose(row.pose.center, [x, 0., 0.])
            self.assertEqual(row.pose.method, "droid_fixed_map")
        self.assertEqual(solver.windows, [(1, 2)])
        self.assertEqual(tracker.stats["window_pairs_accepted"], 0)

    def test_window_size_one_never_requests_temporal_solver(self):
        tracker, solver, _ = scenario([[candidate(0)], [candidate(1)]])
        self.assertEqual([step(tracker, i)[0].sample.index for i in range(2)], [0, 1])
        self.assertEqual(solver.windows, [])
        self.assertEqual(tracker.flush(), [])


if __name__ == "__main__":
    unittest.main()
