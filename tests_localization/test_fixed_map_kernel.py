"""Independent geometry and native fixed-prefix MoBA oracle."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from localization.fixed_map import Candidate, FixedMapSolver, Parameters, QueryFrame
from localization.pose import PoseEstimate
from localization.fixed_map.geometry import (coarse_disparity, camera_center, project_world,
    motion_only, visible_projection, projected_depth)


def vector(center, rotvec=(0., 0., 0.)):
    r = Rotation.from_rotvec(rotvec)
    return np.r_[-r.apply(center), r.as_quat()]


def independent_targets(poses, intrinsics, disps, ii, jj):
    """Explicit Euclidean pinhole oracle, independent of DROID projection code."""
    h, w = disps.shape[-2:]
    v, u = np.mgrid[:h, :w]
    targets = []
    for i, j in zip(ii, jj):
        k, q = intrinsics[i], intrinsics[j]
        z = 1. / disps[i]
        source = np.stack(((u-k[2])/k[0]*z, (v-k[3])/k[1]*z, z), axis=-1)
        world = (source-poses[i, :3]) @ Rotation.from_quat(poses[i, 3:]).as_matrix()
        camera = world @ Rotation.from_quat(poses[j, 3:]).as_matrix().T + poses[j, :3]
        targets.append(camera[..., :2]/camera[..., 2:] * q[:2] + q[2:])
    return np.asarray(targets)


class GeometryTests(unittest.TestCase):
    def test_separate_intrinsics_and_inverse(self):
        point = np.array([[0., 0., 4.]])
        ref = vector([0, 0, 0])
        query = vector([.4, 0, 0])
        a, za = project_world(point, ref, np.array([400., 400., 300., 200.]))
        b, zb = project_world(point, query, np.array([200., 200., 290., 190.]))
        np.testing.assert_allclose(a[0, 0], 300.)
        np.testing.assert_allclose(b[0, 0], 270.)
        np.testing.assert_allclose(za, [4.])
        np.testing.assert_allclose(zb, [4.])
        np.testing.assert_allclose(camera_center(query), [.4, 0, 0])

    def test_exact_coarse_rays_and_invalid_depth(self):
        full = np.ones((24, 32), np.float32)
        full[0, 0] = np.nan
        full[8, 8] = 0.
        full[16, 16] = -1.
        full[8, 24] = .5
        full[9, 25] = 999.  # adjacent pixels must not move the sampled ray
        depth, valid = coarse_disparity(full)
        self.assertEqual(depth.shape, (3, 4))
        self.assertEqual(depth[1, 3], .5)
        self.assertFalse(valid[0, 0])
        self.assertFalse(valid[1, 1])
        self.assertFalse(valid[2, 2])
        self.assertTrue(np.isfinite(depth).all())

    def test_virtual_zoom_preserves_optical_rays(self):
        solver = object.__new__(FixedMapSolver)
        solver.map_focal = np.array([400., 400.])
        solver.config = Parameters()
        solver.h, solver.w = 320, 576
        k = np.array([200., 200., 288., 160.], dtype=np.float32)
        q = QueryFrame(None, k, True, np.zeros((320,576,3), np.uint8))
        with patch.object(solver, '_encode', return_value=None):
            virtual = solver._virtual_query(q)
        self.assertIsNotNone(virtual)
        self.assertEqual(virtual.virtual_scale, 2.)
        np.testing.assert_array_equal(virtual.intrinsics, [400.,400.,288.,160.])
        old_pixel = np.array([320.,180.])
        virtual_pixel = virtual.virtual_scale*(old_pixel-k[2:])+virtual.intrinsics[2:]
        np.testing.assert_allclose((old_pixel-k[2:])/k[:2],
                                   (virtual_pixel-virtual.intrinsics[2:])/virtual.intrinsics[:2])
        np.testing.assert_array_equal(q.intrinsics, k)

    def test_window_keeps_both_independent_views_outside_joint_solve(self):
        solver = object.__new__(FixedMapSolver)
        solver.config = Parameters()
        solver.device = torch.device('cpu')
        solver.stats = dict(temporal_edges=0, window_accepted=0)
        p = PoseEstimate.from_camera_pose([0.,0.,0.], np.eye(3), 'droid_fixed_map')
        a = Candidate(p, 1., dict(reference_ids=[0,1,2], held_out_reference_id=2, median_residual_px=1.))
        b = Candidate(p, 1., dict(reference_ids=[1,2,3], held_out_reference_id=1, median_residual_px=1.))
        poses = torch.zeros((1,6,7)); depths = torch.ones((1,6,16,16)); ks = torch.ones((1,6,4))
        valid = torch.ones_like(depths, dtype=torch.bool)
        w = torch.ones((1,7,16,16)); vis = w.bool(); coords = torch.zeros((1,7,16,16,2))
        optimized = (poses, coords, vis, w, w, w*0.)
        with patch.object(solver, '_pack', return_value=(None, poses, depths, ks, valid)), \
             patch('localization.fixed_map.solver.projected_depth', return_value=(depths[:,0], valid[:,0])), \
             patch('localization.fixed_map.solver.visible_projection', return_value=(coords,vis,w,None)), \
             patch.object(solver, '_optimize', return_value=optimized) as optimize, \
             patch.object(solver, '_quality', side_effect=[a,b]) as quality, \
             patch.object(solver, '_record_peak'):
            query = QueryFrame(None, np.ones(4), True)
            first, second, diagnostics = solver.refine_window(query,a,query,b)
        self.assertTrue(diagnostics['accepted'])
        self.assertEqual(diagnostics['temporal_edges'],1)
        self.assertIs(first,a); self.assertIs(second,b)
        self.assertEqual(optimize.call_args.kwargs['optimize_edges'].tolist(), [True,True,False,False,True,True,True])
        self.assertEqual([x.args[-1] for x in quality.call_args_list],[2,1])

    def test_retry_eligible_only_for_residual_after_geometry_confirmation(self):
        solver = object.__new__(FixedMapSolver)
        solver.config = Parameters()
        solver.device = torch.device('cpu')
        solver.stats = dict(candidates=0, accepted=0, refinement_retries=0)
        query = QueryFrame(None, np.ones(4), True)
        p = PoseEstimate.from_camera_pose([0.,0.,0.], np.eye(3), 'droid_fixed_map')
        accepted = Candidate(p, 1., dict(reason='ok'))
        poses = torch.zeros((1,5,7))
        packed = (None, poses, None, None, None)
        optimized = (poses, None, None, None, None, None)
        for reason, count in (('insufficient_spatial_coverage', 1), ('independent_view_unconfirmed', 1),
                              ('degenerate_geometry', 1), ('dense_residual_too_large', 2)):
            rejected = Candidate(None, 0., dict(reason=reason, view_support=[100,100,100,100]))
            with patch.object(solver, '_rank', return_value=[0,1,2,3]), \
                 patch.object(solver, '_pack', return_value=packed), \
                 patch.object(solver, '_optimize', return_value=optimized) as optimize, \
                 patch.object(solver, '_quality', side_effect=[rejected, accepted]), \
                 patch.object(solver, '_record_peak'):
                result = solver._candidate(query, np.zeros(7), (), 'prior')
            self.assertEqual(optimize.call_count, count)
            self.assertEqual(result.pose is not None, count == 2)

    def test_empty_query_cannot_produce_a_pose(self):
        solver = object.__new__(FixedMapSolver)
        query = QueryFrame(None, np.ones(4), False)
        with patch.object(solver, '_candidate') as attempted:
            result = solver.localize(query, None, global_search=True)
        self.assertIsNone(result[0].pose)
        self.assertEqual(result[0].diagnostics['reason'], 'empty_query')
        attempted.assert_not_called()


@unittest.skipUnless(torch.cuda.is_available(), 'native MoBA requires CUDA')
class NativeGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native = str(Path(__file__).resolve().parents[1] / 'droid_slam')
        if native not in sys.path:
            sys.path.insert(0, native)

    @staticmethod
    def cuda(a, dtype=torch.float32):
        return torch.as_tensor(np.asarray(a), dtype=dtype, device='cuda')[None]

    def test_fixed_prefix_motion_only_independent_targets(self):
        h,w=24,32
        v,u=np.mgrid[:h,:w]
        truth=np.array([vector([-.6,0,0]), vector([0,0,0]), vector([.7,0,0]),
                        vector([.4,.15,.1],[.09,-.035,.04])])
        init=truth.copy(); init[-1]=vector([.21,.2,-.01],[.05,-.015,.01])
        intr=np.array([[45.,44.,16.,12.]]*3+[[25.,24.,15.,11.]])
        z=3.+np.sin(v*.12)*.6+np.cos(u*.18)*.7
        d=np.array([1./z]*3+[np.ones_like(z)])
        ii,jj=[0,1,2],[3,3,3]
        target=self.cuda(independent_targets(truth,intr,d,ii,jj))
        poses,disps,ks=self.cuda(init),self.cuda(d),self.cuda(intr)
        start, saved=poses.clone(),disps.clone()
        result=motion_only(target, torch.ones_like(target), poses,disps,ks,
                           torch.tensor(ii,device='cuda'),torch.tensor(jj,device='cuda'),3, steps=12)
        self.assertTrue(torch.equal(poses,start) and torch.equal(disps,saved))
        self.assertTrue(torch.equal(result[:,:3],start[:,:3]))
        final=result[0,3].cpu().numpy()
        self.assertLess(np.linalg.norm(camera_center(final)-[.4,.15,.1]),.01)
        angle=(Rotation.from_quat(final[3:]) * Rotation.from_quat(truth[-1,3:]).inv()).magnitude()
        self.assertLess(angle,np.deg2rad(1.))

    def test_visibility_behind_outside_invalid_and_occlusion(self):
        h,w=16,16
        poses=self.cuda([vector([0,0,0]),vector([0,0,0]),vector([0,0,0])])
        ks=self.cuda([[10.,10.,8.,8.]]*3)
        disps=self.cuda(np.array([np.ones((h,w))*.25,np.ones((h,w))*.5,np.ones((h,w))]))
        valid=torch.ones_like(disps,dtype=torch.bool); valid[:,0,5,5]=False
        ii=torch.tensor([0,1],device='cuda'); jj=torch.tensor([2,2],device='cuda')
        _, visible, _, _=visible_projection(poses,disps,ks,ii,jj,valid)
        self.assertFalse(visible[0,0].any()) # farther surface masked by closer map source
        self.assertTrue(visible[0,1].all())
        depth,mask=projected_depth(poses,disps,ks,2,valid,2)
        self.assertTrue(mask.all()); self.assertTrue(torch.allclose(depth,torch.full_like(depth,.5)))
        _, missing = projected_depth(poses,disps,ks,2,torch.zeros_like(valid),2)
        self.assertFalse(missing.any())
        # Move the query far behind the map or sideways so projected support disappears.
        for center in ([0,0,10.],[100,0,0]):
            moved=poses.clone(); moved[0,2]=self.cuda(vector(center))[0]
            _, seen, _, _=visible_projection(moved,disps,ks,ii,jj,valid)
            self.assertFalse(seen.any())

    def test_temporal_edge_couples_queries_independently_of_single_frame_solves(self):
        # The absolute observation of A changes; the absolute B target is held fixed.
        # Compare separate single-query calls (no coupling) to a true A→B edge.
        h,w=24,32; v,u=np.mgrid[:h,:w]
        z=4.+.6*np.sin(v*.17)+.9*np.cos(u*.2)
        refs=[vector([-.6,0,0]), vector([.6,0,0])]
        a,b=vector([.2,.1,0.]),vector([.4,.1,.05])
        shifted=vector([.33,.1,0.])
        intr=np.array([[45.,44.,16.,12.]]*2+[[32.,31.,15.,11.]]*2)
        d=np.array([1./z]*3+[np.ones_like(z)])
        truth=np.array(refs+[a,b]); init=truth.copy()
        ii,jj=[0,1,0,1,2],[2,2,3,3,3]
        base=independent_targets(truth,intr,d,ii,jj)
        changed=base.copy()
        changed[:2]=independent_targets(np.array(refs+[shifted,b]),intr,d,ii[:2],jj[:2])
        def solve(data, poses, disparities, K, i,j,fixed):
            t=self.cuda(data)
            return motion_only(t,torch.ones_like(t),self.cuda(poses),self.cuda(disparities),self.cuda(K),
                               torch.tensor(i,device='cuda'),torch.tensor(j,device='cuda'),fixed,steps=12)
        # B alone sees identical observations in both conditions.
        def independent_b(targets):
            return solve(targets[2:4],init[[0,1,3]],d[[0,1,3]],intr[[0,1,3]], [0,1],[2,2],2)[0,2].cpu().numpy()
        np.testing.assert_array_equal(independent_b(base),independent_b(changed))
        first=solve(base,init,d,intr,ii,jj,2)[0].cpu().numpy()
        second=solve(changed,init,d,intr,ii,jj,2)[0].cpu().numpy()
        self.assertGreater(np.linalg.norm(camera_center(second[3])-camera_center(first[3])), .003)
        np.testing.assert_allclose(first[:2], second[:2], atol=0.)
        self.assertLess(np.linalg.norm(camera_center(first[3])-camera_center(b)),.01)


if __name__ == '__main__':
    unittest.main()
