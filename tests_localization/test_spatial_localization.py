"""A known start is a spatial candidate prior, never a reported measurement."""
import unittest
from dataclasses import replace

import cv2
import numpy as np

from localization.features import FeatureConfig, FeatureDatabase, ReferenceFeatures
from localization.live_matcher import MatchResult
from localization.map import intrinsic_matrix
from localization.pose import PoseConfig
from localization.realtime import LiveTracker, SpatialSearchConfig


class Matcher:
    info = {"reference_ids": [0, 1, 2, 3], "first_center": [0., 0., 0.]}

    def __init__(self):
        self.busy = False
        self.request = None
        self.result = None

    def submit(self, request):
        if self.busy:
            return False
        self.request = request
        self.busy = True
        return True

    def poll(self):
        result, self.result = self.result, None
        if result is not None:
            self.busy = False
        return result


class SpatialLocalizationTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        cv2.setRNGSeed(42)
        rng = np.random.default_rng(123)
        self.gray = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), np.uint8), (3, 3), .6)
        self.K = intrinsic_matrix([280., 280., 160., 120.])
        self.pose_config = PoseConfig()
        config = FeatureConfig(max_features=500)
        detector = cv2.SIFT_create(nfeatures=config.max_features)
        keypoints, descriptors = detector.detectAndCompute(self.gray, None)
        uv = np.array([k.pt for k in keypoints])
        xyz = np.c_[(uv - [160., 120.]) / 280. * 3., np.full(len(uv), 3.)]
        self.ref = ReferenceFeatures(0, uv, xyz, descriptors)
        duplicate = ReferenceFeatures(1, uv, xyz + [8., 0., 0.], descriptors.copy())
        self.database = FeatureDatabase([self.ref, duplicate], config, [[0., 0., 0.], [8., 0., 0.]])
        self.config = config

    def test_known_start_removes_distant_duplicate_but_keeps_geometric_measurement(self):
        db = self.database
        ambiguous, reason = db.localize(self.gray, self.K, self.pose_config)
        self.assertIsNone(ambiguous)
        self.assertEqual(reason, "ambiguous_place")
        moved = cv2.warpAffine(self.gray, np.float32([[1, 0, 4], [0, 1, 0]]), (320, 240))
        pose, reason = db.localize(moved, self.K, self.pose_config, center=[0., 0., 0.], radius=.5)
        self.assertEqual(reason, "ok")
        np.testing.assert_allclose(pose.center, [-4 * 3 / 280, 0, 0], atol=.01)
        self.assertGreater(np.linalg.norm(pose.center), .02)
        rejected, reason = db.localize(moved, self.K, self.pose_config,
                                      center=[0., 0., 0.], radius=.02)
        self.assertIsNone(rejected)
        self.assertEqual(reason, "pose_outside_spatial_prior")

    def test_bounded_retrieval_still_checks_geometric_pose(self):
        rng = np.random.default_rng(14)
        refs = [ReferenceFeatures(j, self.ref.uv, self.ref.xyz + [j*5., 0, 0],
                                 rng.uniform(0, 150, self.ref.descriptors.shape).astype(np.float32))
                for j in range(1, 10)] + [self.ref]
        db = FeatureDatabase(refs, self.config)
        pose, reason = db.localize(self.gray, self.K, self.pose_config, max_references=2)
        self.assertEqual(reason, "ok")
        np.testing.assert_allclose(pose.center, 0., atol=.01)
        self.assertIsNotNone(db.retrieval)

    def test_sift_contrast_threshold_is_validated_and_used(self):
        with self.assertRaises(ValueError):
            FeatureConfig(contrast_threshold=0.)
        db = FeatureDatabase([self.ref], FeatureConfig(contrast_threshold=.02))
        self.assertAlmostEqual(db.sift.getContrastThreshold(), .02)

    def test_tracker_uses_prior_until_verified_and_recovers_globally_after_loss(self):
        matcher = Matcher()
        now = 10.
        tracker = LiveTracker(matcher, self.pose_config, clock=lambda: now, search=SpatialSearchConfig())
        def step(i, image):
            return tracker.process_frame(i, image, self.K, now)
        self.assertIsNone(step(0, self.gray)[0])
        initial = matcher.request
        np.testing.assert_allclose(initial.center, 0.)
        self.assertEqual(initial.radius, .5)
        self.assertEqual(initial.max_references, 24)
        # Rejection must not publish a pose or silently drop the known-start prior.
        matcher.result = MatchResult(initial, None, "no_geometric_solution", 10.)
        now += .03
        self.assertIsNone(step(1, self.gray)[0])
        np.testing.assert_allclose(matcher.request.center, 0.)
        moved = cv2.warpAffine(self.gray, np.float32([[1, 0, 4], [0, 1, 0]]), (320, 240))
        pose, _ = self.database.localize(moved, self.K, self.pose_config, center=[0, 0, 0], radius=.5)
        # The successful result belongs to this image; use same image on propagation.
        tracker.history[-1] = replace(tracker.history[-1], gray=moved)
        matcher.result = MatchResult(matcher.request, pose, "ok", 10.)
        now += .03
        accepted, status, _ = step(2, moved)
        self.assertEqual(status, "localized")
        np.testing.assert_allclose(accepted.center, pose.center, atol=.005)
        now += .04
        self.assertIsNone(step(3, np.zeros_like(self.gray))[0])
        np.testing.assert_allclose(matcher.request.center, accepted.center)
        self.assertIsNone(matcher.request.reference_ids)
        self.assertEqual(matcher.request.max_references, 24)
        self.assertTrue(matcher.request.global_search)
        self.assertEqual(matcher.request.min_inliers, 40)

    def test_initial_prior_has_bounded_retry_then_global_search(self):
        matcher = Matcher()
        now = 10.
        tracker = LiveTracker(matcher, self.pose_config, clock=lambda: now,
                              search=SpatialSearchConfig(initial_timeout=.1))
        pose, _, _ = tracker.process_frame(0, self.gray, self.K, now)
        self.assertIsNone(pose)
        self.assertIsNotNone(matcher.request.center)
        matcher.result = MatchResult(matcher.request, None, "no_geometric_solution", 100.)
        now += .15
        pose, _, _ = tracker.process_frame(1, self.gray, self.K, now)
        self.assertIsNone(pose)
        np.testing.assert_allclose(matcher.request.center, 0.)
        self.assertIsNone(matcher.request.reference_ids)
        self.assertEqual(matcher.request.max_references, 24)
        self.assertTrue(matcher.request.global_search)
        self.assertEqual(matcher.request.min_inliers, 40)
        self.assertAlmostEqual(matcher.request.radius, .5 + .5 * .15)

    def test_motion_bound_survives_invalidate_and_expands_until_real_recovery(self):
        matcher = Matcher()
        now = 10.
        tracker = LiveTracker(matcher, self.pose_config, clock=lambda: now,
                              search=SpatialSearchConfig())
        near, _ = self.database.localize(self.gray, self.K, self.pose_config, center=[0, 0, 0], radius=.5)
        tracker.process_frame(0, self.gray, self.K, now)
        matcher.result = MatchResult(matcher.request, near, "ok", 5.)
        now += .05
        accepted, _, _ = tracker.process_frame(1, self.gray, self.K, now)
        self.assertIsNotNone(accepted)
        tracker.invalidate("LOST")
        now += .05
        tracker.process_frame(2, self.gray, self.K, now)
        request = matcher.request
        np.testing.assert_allclose(request.center, accepted.center)
        self.assertAlmostEqual(request.radius, .8 + .5 * .05)
        jump = np.array([3., 0., 0.])
        far = replace(near, xyz=near.xyz + jump, tvec=near.tvec - near.rotation @ jump[:, None])
        matcher.result = MatchResult(request, far, "ok", 5.)
        now += .05
        pose, _, _ = tracker.process_frame(3, self.gray, self.K, now)
        self.assertIsNone(pose)
        self.assertEqual(tracker.stats["motion_rejections"], 1)
        self.assertGreater(matcher.request.radius, request.radius)
        # The worker has the higher recovery minimum; a defensive tracker also
        # rejects a response violating that support contract.
        low = replace(near, uv=near.uv[:25], xyz=near.xyz[:25])
        matcher.result = MatchResult(matcher.request, low, "ok", 5.)
        now += .05
        self.assertIsNone(tracker.process_frame(4, self.gray, self.K, now)[0])
        self.assertEqual(tracker.stats["support_rejections"], 1)
        matcher.result = MatchResult(matcher.request, near, "ok", 5.)
        now += .05
        pose, status, _ = tracker.process_frame(5, self.gray, self.K, now)
        self.assertEqual(status, "relocalized")
        np.testing.assert_allclose(pose.center, near.center, atol=.01)


if __name__ == "__main__":
    unittest.main()
