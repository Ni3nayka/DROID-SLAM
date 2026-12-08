import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from rgbd_reconstruction.revisit import (
    _sample_points, _verify, estimate_rigid_ransac, find_revisit_edges,
)


class RevisitTests(unittest.TestCase):
    def test_metric_ransac_with_outliers(self):
        rng = np.random.default_rng(17)
        p = rng.uniform(-1, 1, (160, 3))
        angle = .25
        r = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                      [-np.sin(angle), 0, np.cos(angle)]])
        t = np.array([.15, -.05, .2])
        q = p @ r.T + t + rng.normal(0, .003, p.shape)
        q[::3] = rng.uniform(-2, 2, q[::3].shape)
        matrix, inliers = estimate_rigid_ransac(p, q, threshold=.02, seed=4)
        self.assertGreaterEqual(inliers.sum(), 105)
        self.assertFalse(inliers[::3].any())
        np.testing.assert_allclose(matrix[:3, :3], r, atol=.003)
        np.testing.assert_allclose(matrix[:3, 3], t, atol=.003)
        self.assertAlmostEqual(np.linalg.det(matrix[:3, :3]), 1.)

    def test_depth_holes_and_discontinuities(self):
        depth = np.full((30, 30), 2., np.float32)
        depth[8:13, 8:13] = 0.
        depth[8:10, 8:13] = 2.
        depth[20:25, 20:25] = 0.
        depth[3:8, 17:19] = 4.
        uv = np.array([[10, 10], [22, 22], [18, 5], [0, 0]])
        points = _sample_points(depth, uv, [20., 20., 15., 15.])
        np.testing.assert_allclose(points[0], [-.5, -.5, 2.])
        self.assertTrue(np.isnan(points[1:]).all())

    def test_planar_or_missing_overlap_rejected(self):
        u, v = np.meshgrid(np.linspace(10, 89, 10), np.linspace(10, 89, 10))
        uv = np.column_stack([u.ravel(), v.ravel()])
        k = np.array([100., 100., 50., 50.])
        da = np.full((100, 100), 2., np.float32)
        p = _sample_points(da, uv, k)
        transform, reason, _ = _verify(p, p, uv, uv, da, da, k, k, np.eye(4), seed=0,
                                       gravity_source=[0., 0., 1.], gravity_target=[0., 0., 1.])
        self.assertIsNone(transform)
        self.assertEqual(reason, "floor_like_planar_geometry")

        # Nonplanar matched points alone must not overcome independent depth
        # reprojection disagreement over the rest of the frame.
        p[:, 2] += np.where(uv[:, 0] < 50, .5, -.5)
        db = np.full_like(da, 4.)
        transform, reason, _ = _verify(p, p, uv, uv, da, db, k, k, np.eye(4), seed=0)
        self.assertIsNone(transform)
        self.assertEqual(reason, "independent_depth_disagreement")

    def test_textured_wall_plane_and_line_or_wrong_prior_rejection(self):
        # Non-collinear matched points on a wall have a full 6-DoF rigid
        # constraint. Distinct from floor-only / untextured point-to-plane.
        u, v = np.meshgrid(np.linspace(10, 89, 13), np.linspace(10, 89, 13))
        uv = np.column_stack([u.ravel(), v.ravel()])
        k = np.array([100., 100., 50., 50.])
        depth = np.full((100, 100), 2., np.float32)
        p = _sample_points(depth, uv, k)
        q = p + [.10, 0., 0.]
        uvj = uv + [5., 0.]
        t, reason, stats = _verify(p, q, uv, uvj, depth, depth, k, k, np.eye(4), seed=1)
        self.assertEqual(reason, "accepted", stats)
        self.assertEqual(stats["verification_branch"], "textured_wall_plane")
        np.testing.assert_allclose(t[:3, 3], [.10, 0., 0.], atol=1e-8)
        self.assertGreaterEqual(stats["planar_heldout"]["holdout_inliers"], 8)
        wrong_prior = np.eye(4)
        wrong_prior[0, 3] = 1.5
        t, reason, _ = _verify(p, q, uv, uvj, depth, depth, k, k, wrong_prior, seed=1)
        self.assertIsNone(t)
        self.assertEqual(reason, "planar_pose_prior_disagreement")
        p[:, 1] *= .04
        q = p + [.10, 0., 0.]
        t, reason, _ = _verify(p, q, uv, uvj, depth, depth, k, k, np.eye(4), seed=1)
        self.assertIsNone(t)
        self.assertEqual(reason, "degenerate_line_geometry")

    def test_candidate_budget_includes_long_separation(self):
        rng = np.random.default_rng(11)
        h, w = 160, 240
        image = rng.integers(0, 256, (3, h, w), dtype=np.uint8)
        # Repeated images deliberately give plentiful appearance candidates.
        # The long separation channel must not lose its half of the budget.
        blob = {"images": np.repeat(image[None], 6, axis=0),
                "tstamps": np.arange(6, dtype=float),
                "intrinsics": np.tile([180., 180., w/2, h/2], (6, 1))/8.}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            np.save(root / "depth.npy", np.ones((h, w), np.float32))
            rows = [{"timestamp_ns": int(t*1e9), "depth": "depth.npy"}
                    for t in (0, 10, 20, 50, 60, 70)]
            prior = np.repeat(np.eye(4)[None], 6, axis=0)
            edges, report = find_revisit_edges(blob, root, rows, prior, max_candidates=4)
            # The wall is textured and genuinely repeated, so valid planar
            # observations are allowed. Candidate-channel quota is independent.
            self.assertEqual(report["attempted_pairs"], 4)
            self.assertEqual(report["attempted_long_pairs"], 2)

    def test_nonadjacent_observed_transform(self):
        rng = np.random.default_rng(7)
        h, w = 240, 320
        grey = rng.integers(0, 256, (h, w), dtype=np.uint8)
        grey = cv2.GaussianBlur(grey, (3, 3), .8)
        source = np.repeat(grey[None], 3, axis=0)
        target = np.zeros_like(source)
        # Different depths give integer image translations on each half.
        # i→j translation is +.1m in x, fx=100, thus shifts 10px at
        # 1m and 5px at 2m (source camera centre moves left).
        target[:, :h//2, 10:] = source[:, :h//2, :-10]
        target[:, h//2:, 5:] = source[:, h//2:, :-5]
        depth = np.ones((h, w), np.float32)
        depth[h//2:] = 2.
        depth[::7, ::7] = 0.
        target_depth = np.ones((h, w), np.float32)
        target_depth[h//2:] = 2.
        target_depth[::5, ::5] = 0.
        images = np.stack([source, rng.integers(0, 256, source.shape, dtype=np.uint8), target])
        blob = {"images": images, "tstamps": np.array([0., 2., 4.]),
                "intrinsics": np.tile([100., 100., w/2, h/2], (3, 1)) / 8.,
                "disps": np.ones((3, h, w), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            np.save(root / "source.npy", depth)
            np.save(root / "target.npy", target_depth)
            rows = [{"timestamp_ns": i * 5_000_000_000} for i in range(5)]
            rows[0]["depth"], rows[4]["depth"] = "source.npy", "target.npy"
            # Deliberately inaccurate pose prior: estimates should come from
            # RGB-D observations and not copy the identity transform.
            prior = np.repeat(np.eye(4)[None], 3, axis=0)
            edges, report = find_revisit_edges(blob, root, rows, prior, max_candidates=10, seed=4)
            self.assertEqual(report["accepted_edges"], 1, report)
            edge = edges[0]
            self.assertEqual((edge["i"], edge["j"]), (0, 2))
            np.testing.assert_allclose(edge["transform"][:3, 3], [.1, 0, 0], atol=.01)
            np.testing.assert_allclose(edge["transform"][:3, :3], np.eye(3), atol=.01)
            self.assertGreater(edge["verification"]["inliers"], 50)
            edges, report = find_revisit_edges(blob, root, rows, prior, min_time_separation=21.)
            self.assertEqual(edges, [])
            self.assertEqual(report["attempted_pairs"], 0)

            # Raw depth absent: predicted DROID depth must not supply an
            # apparently independent revisit edge.
            del rows[4]["depth"]
            edges, report = find_revisit_edges(blob, root, rows, prior)
            self.assertEqual(edges, [])
            self.assertEqual(report["raw_depth_keyframes"], 1)


if __name__ == "__main__":
    unittest.main()
