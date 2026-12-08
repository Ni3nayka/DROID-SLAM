"""Pose conventions, withheld edges, and coherent trajectory corrections."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from rgbd_reconstruction.refinement import (camera_matrices, stored_poses,
    split_edges, edge_errors, corrected_trajectory)


class RefinementTests(unittest.TestCase):
    def test_world_camera_roundtrip_with_rotation_and_translation(self):
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler('xyz', [[20, 40, -30], [0, 0, 0], [90, 5, 120]], degrees=True).as_matrix()
        poses[:, :3, 3] = [[2, -3, 4], [1, 2, 0], [-4, 1, 2]]
        np.testing.assert_allclose(camera_matrices({'poses': stored_poses(poses)}), poses, atol=3e-7)

    def test_edge_convention_and_holdout(self):
        poses = np.tile(np.eye(4), (2, 1, 1))
        poses[1, :3, :3] = Rotation.from_euler('y', 30, degrees=True).as_matrix()
        poses[1, :3, 3] = [1, 2, 3]
        edge = {'i': 0, 'j': 1, 'transform': np.linalg.inv(poses[1]) @ poses[0]}
        self.assertAlmostEqual(edge_errors(poses, [edge])['translation_median_m'], 0.)
        train, holdout = split_edges([dict(edge, number=i) for i in range(12)])
        self.assertEqual(len(train), 10)
        self.assertEqual([edge['number'] for edge in holdout], [4, 9])
        self.assertFalse(set(e['number'] for e in train) & set(e['number'] for e in holdout))
        train, holdout = split_edges([dict(edge, number=i) for i in range(2)])
        self.assertEqual(len(train), 1)
        self.assertEqual(len(holdout), 1)

    def test_dense_trajectory_exact_keyframes_and_interpolated_corrections(self):
        old = np.tile(np.eye(4), (2, 1, 1))
        old[1, 0, 3] = 2.
        new = old.copy(); new[1, 1, 3] = 1.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trajectory.csv'
            with path.open('w') as stream:
                writer = csv.writer(stream)
                writer.writerow(['index', 'source_index', 'timestamp_ns', 'time_sec', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
                for i in range(4):
                    # Mimic trajectory-filler's small deviations even at KFs.
                    writer.writerow([i, i*2, 1000000000+i, i, i+.01, .01, 0, 0, 0, 0, 1])
            result = corrected_trajectory(path, [0, 2], old, new)
        np.testing.assert_allclose([result[0][k] for k in ('x', 'y', 'z')], [0, 0, 0])
        np.testing.assert_allclose([result[2][k] for k in ('x', 'y', 'z')], [2, 1, 0])
        self.assertAlmostEqual(result[1]['y'], .51)
        self.assertAlmostEqual(result[3]['y'], 1.01)
        self.assertEqual(result[1]['timestamp_ns'], '1000000001')


if __name__ == '__main__':
    unittest.main()
