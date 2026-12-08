"""Synthetic checks of the offline soft floor + revisit graph."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rgbd_reconstruction.refinement_geometry import (
    estimate_floor_observations, optimize_poses,
)


class RefinementGeometryTests(unittest.TestCase):
    def test_raw_planes_reject_obstacles_and_bad_frames(self):
        h, w = 192, 320
        k = np.array([250., 250., 160., 96.])
        y, x = np.indices((h,w))
        normal = np.array([.005, .9975, -.07])
        normal /= np.linalg.norm(normal)
        denom = normal[0]*(x-k[2])/k[0] + normal[1]*(y-k[3])/k[1] + normal[2]

        def plane(height):
            depth = np.zeros((h,w), dtype=np.float32)
            np.divide(height, denom, out=depth, where=denom > .01)
            depth[depth > 3.] = 0.
            return depth

        rng = np.random.default_rng(10)
        poses = np.zeros((8,7)); poses[:,6] = 1.
        rows = []
        with tempfile.TemporaryDirectory() as root:
            for i in range(8):
                row = {'index': i}
                if i != 0:
                    depth = plane(.18 if i < 7 else .10)
                    # Occluding vertical object. Depth outliers and holes
                    # remain measurements, but must not fix the floor fit.
                    depth[110:, 118:185] = .51
                    valid = depth > 0
                    depth[valid] += rng.normal(0,.001, valid.sum())
                    depth[rng.random(depth.shape) < .1] = 0.
                    path = f'{i}.npy'
                    np.save(Path(root) / path, depth)
                    row['depth'] = path
                rows.append(row)
            blob = dict(tstamps=np.arange(8,dtype=float), poses=poses,
                        intrinsics=np.tile(k/8.,(8,1)),
                        images=np.empty((8,3,h,w), dtype=np.uint8))
            obs, ref, report = estimate_floor_observations(blob, root, rows)
            self.assertEqual([o['index'] for o in obs], list(range(1,7)))
            self.assertEqual(report['sensor_keyframes'], 7)
            self.assertEqual(report['accepted_keyframes'], 6)
            self.assertAlmostEqual(ref['offset_world'], -.18, delta=.002)
            np.testing.assert_allclose(ref['normal_world'], normal, atol=.003)
            self.assertLess(report['median_inlier_rmse_m'], .002)
            with self.assertRaises(ValueError):
                estimate_floor_observations(blob, root, [{'index':i} for i in range(8)])

    def test_soft_priors_correct_drift_not_yaw_or_in_plane_motion(self):
        n = 18
        phase = np.linspace(0,1,n)
        p = np.tile(np.eye(4), (n,1,1))
        yaw = .25 + phase*.6
        r = Rotation.from_euler('y',yaw[:, None]).as_matrix()
        p[:,:3,:3] = Rotation.from_euler('z',phase[:, None]*8,degrees=True).as_matrix() @ r
        p[:,0,3] = 1.+phase*1.2
        p[:,1,3] = .3+phase*.18
        p[:,2,3] = .2+phase*.4
        reference = dict(normal_world=np.array([0.,1.,0.]),offset_world=-.48)
        observations = [dict(index=i, normal_camera=np.array([0.,1.,0.]), offset_camera=-.18,
                             confidence=1.) for i in range(n)]
        q, report = optimize_poses(p, observations, reference, [])
        self.assertTrue(report['success'])
        np.testing.assert_array_equal(q[0],p[0])
        self.assertLess(report['cost_after'], .1*report['cost_before'])
        self.assertLess(report['after']['floor_height_rmse_m'], .004)
        self.assertLess(report['after']['floor_normal_rmse_deg'], .5)
        # The robot still translates along the floor by over 1m and rotates
        # around its normal by ~34 degrees. No hard assignments to zero.
        self.assertGreater(np.linalg.norm((q[-1,:3,3]-q[0,:3,3])[[0,2]]), 1.)
        delta_rot = Rotation.from_matrix(q[-1,:3,:3] @ q[0,:3,:3].T).as_rotvec()
        self.assertAlmostEqual(delta_rot[1], .6, delta=.05)
        self.assertGreater(abs(q[-1,1,3]-.3), 1e-6)

    def test_revisit_transform_camera_i_to_camera_j(self):
        n = 14
        phase = np.linspace(0,1,n)
        truth = np.tile(np.eye(4),(n,1,1))
        truth[:,0,3] = .3*np.sin(np.pi*phase)
        truth[:,2,3] = phase*.2
        truth[:,:3,:3] = Rotation.from_euler('y', phase[:,None]*.35).as_matrix()
        p = truth.copy()
        p[:,0,3] += .2*phase
        p[:,:3,:3] = Rotation.from_euler('y', .2*phase[:,None]).as_matrix() @ truth[:,:3,:3]
        edge = dict(i=0,j=n-1,transform=np.linalg.inv(truth[-1]) @ truth[0],
                    translation_sigma=.005,rotation_sigma_deg=.3,confidence={'inliers':30},weight=.9)
        q, report = optimize_poses(p, [], dict(normal_world=[0.,1.,0.],offset_world=-.18), [edge])
        transform = np.linalg.inv(q[-1]) @ q[0]
        np.testing.assert_allclose(transform,edge['transform'],atol=.004)
        self.assertLess(report['after']['loop_translation_rmse_m'], .004)
        self.assertLess(report['after']['loop_rotation_rmse_deg'], .3)
        self.assertTrue(report['pose0_fixed'])
        np.testing.assert_array_equal(q[0],p[0])

    def test_invalid_inputs(self):
        p = np.tile(np.eye(4),(2,1,1))
        ref = dict(normal_world=[0.,1.,0.],offset_world=-.18)
        good = dict(index=1,normal_camera=[0.,1.,0.],offset_camera=-.18,confidence=1.)
        for obs in ([good,good],[dict(good,index=2)],[dict(good,normal_camera=[0.,2.,0.])],
                    [dict(good,offset_camera=float('nan'))],[dict(good,confidence=0.)]):
            with self.subTest(obs=obs), self.assertRaises(ValueError):
                optimize_poses(p,obs,ref,[])
        bad = p.copy(); bad[1,0,0] = -1.
        with self.assertRaises(ValueError):
            optimize_poses(bad,[],ref,[])
        with self.assertRaises(ValueError):
            optimize_poses(p,[],ref,[dict(i=0,j=0,transform=np.eye(4))])


if __name__ == '__main__':
    unittest.main()
