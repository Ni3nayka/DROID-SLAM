"""CPU TSDF regression using known metric sensor measurements and poses."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rgbd_reconstruction.fusion import integrate_tsdf, _consistent_depth


class TSDFFusionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.prepared = Path(temp.name)
        n, h, w = 5, 48, 64
        self.blob = {
            "images": torch.empty((n, 3, h, w), dtype=torch.uint8),
            # Deliberately incompatible predicted 10 m depth: never integrate it.
            "disps": torch.full((n, h, w), .1),
            "intrinsics": torch.tensor([54., 54., 31.5, 23.5]).repeat(n, 1) / 8.,
            "tstamps": torch.arange(n, dtype=torch.float32),
        }
        self.blob["images"][:] = torch.tensor([50, 120, 230], dtype=torch.uint8)[None, :, None, None]
        self.rows = [{"index": i} for i in range(n)]
        self.c2w = np.tile(np.eye(4), (n, 1, 1))
        # Two slightly different viewpoints of a world-fixed Z=2m plane.
        self.c2w[0, :3, 3] = [0.15, 0., .4]
        self.c2w[1, :3, 3] = [0.25, 0., .6]
        angle = .1
        self.c2w[1, :3, :3] = [[np.cos(angle), -np.sin(angle), 0.],
                              [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]]
        self.c2w[2, :3, 3] = [0.2, -.02, .5]
        # Missing and zero-only depth frames must not add any geometry.
        self.c2w[3:, :3, 3] = [20., 20., 20.]
        self.shape = h, w
        for i in (0, 1, 2, 4):
            self.rows[i]["depth"] = f"{i}.npy"
            depth = np.full((h, w), 2. - self.c2w[i, 2, 3], dtype=np.float32)
            if i == 4:
                depth.fill(0.)
            np.save(self.prepared / self.rows[i]["depth"], depth)

    def fuse(self, **kwargs):
        return integrate_tsdf(self.blob, self.prepared, self.rows, self.c2w,
                              voxel_size=.025, sdf_trunc=.075, **kwargs)

    def test_measured_plane_fused_in_world_coordinates_with_rgb(self):
        points, colors, mesh, report = self.fuse()
        self.assertEqual(points.dtype, np.float32)
        self.assertEqual(colors.dtype, np.float32)
        self.assertGreater(len(points), 1000)
        self.assertGreater(len(mesh.triangles), 1000)
        np.testing.assert_allclose(points[:, 2], 2., atol=.012)
        np.testing.assert_allclose(colors, np.broadcast_to(np.array([230, 120, 50]) / 255.,
                                                            colors.shape), atol=1e-5)
        self.assertLess(float(np.max(np.abs(points))), 3.)
        self.assertEqual(report["integrated_indices"], [0, 1, 2])
        self.assertEqual(report["missing_depth_indices"], [3])
        self.assertEqual(report["empty_depth_indices"], [4])
        self.assertEqual(report["raw_sensor_pixels"], 3 * np.prod(self.shape))
        self.assertEqual(report["range_candidate_sensor_pixels"], 3 * np.prod(self.shape))
        self.assertGreater(report["integrated_sensor_pixels"], 0.6 * report["raw_sensor_pixels"])
        self.assertLess(report["integrated_sensor_pixels"], report["raw_sensor_pixels"])

    def test_temporal_consistency_rejects_single_view_outlier_patch(self):
        depth = np.load(self.prepared / self.rows[0]["depth"], allow_pickle=False)
        depth[12:24, 18:32] = 4.
        np.save(self.prepared / self.rows[0]["depth"], depth)
        points, _, _, report = self.fuse()
        np.testing.assert_allclose(points[:, 2], 2., atol=.012)
        self.assertEqual(report["raw_sensor_pixels"], report["range_candidate_sensor_pixels"])
        self.assertLess(report["consistent_sensor_pixels"], report["range_candidate_sensor_pixels"])

    def test_global_cutoff_rejects_persistently_far_patch(self):
        self.blob["disps"].fill_(1.)  # 4m maximum accepted depth, not the local prediction.
        for i in range(3):
            depth = np.load(self.prepared / self.rows[i]["depth"], allow_pickle=False)
            depth[12:24, 18:32] = 6. - self.c2w[i, 2, 3]
            np.save(self.prepared / self.rows[i]["depth"], depth)
        points, _, _, report = self.fuse()
        self.assertEqual(report["global_range_cutoff_m"], 4.)
        self.assertEqual(report["raw_sensor_pixels"] - report["range_candidate_sensor_pixels"], 3*12*14)
        np.testing.assert_allclose(points[:, 2], 2., atol=.012)

    def test_neighbor_votes_are_distinct_views_and_holes_stay_holes(self):
        intrinsic = np.array([3., 3., 1.5, 1.5])
        source = np.full((4, 4), 2., dtype=np.float32)
        source[1, 1] = 0.
        source[2, 2] = 5.
        other = np.full_like(source, 2.)
        neighbor = (other, intrinsic, np.eye(4))
        count_one = _consistent_depth(source, intrinsic, [neighbor], min_views=2, abs_tol=.03, rel_tol=.01)
        self.assertFalse(count_one.any())
        count_two = _consistent_depth(source, intrinsic, [neighbor, neighbor], min_views=2, abs_tol=.03, rel_tol=.01)
        np.testing.assert_array_equal(count_two, source == 2.)

    def test_rejects_invalid_depth(self):
        depth = np.ones(self.shape, dtype=np.float32)
        depth[0, 0] = np.nan
        np.save(self.prepared / self.rows[0]["depth"], depth)
        with self.assertRaisesRegex(ValueError, "Invalid prepared metric depth"):
            self.fuse()

    def test_saturated_rgb_stays_in_range_after_interpolation(self):
        self.blob["images"][:] = 255
        _, colors, mesh, _ = self.fuse()
        self.assertTrue(np.all((colors >= 0.) & (colors <= 1.)))
        mesh_colors = np.asarray(mesh.vertex_colors)
        self.assertTrue(np.all((mesh_colors >= 0.) & (mesh_colors <= 1.)))
        np.testing.assert_allclose(colors, 1., atol=1e-6)
        np.testing.assert_allclose(mesh_colors, 1., atol=1e-6)

    def test_rejects_nonrigid_transform(self):
        self.c2w[0, 0, 0] = 0.5
        with self.assertRaisesRegex(ValueError, "rigid SE"):
            self.fuse()

    def test_no_sensor_depth_is_not_replaced_with_predicted_depth(self):
        self.rows = [{"index": i} for i in range(len(self.rows))]
        with self.assertRaisesRegex(ValueError, "No keyframes with usable measured"):
            self.fuse()


if __name__ == "__main__":
    unittest.main()
