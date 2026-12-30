"""CPU oracle for native evidence and common-snapshot relative geometry."""

import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from localization.continuous.native import (dense_quality, relative_from_snapshot, relative_gate,
                                              NativeConfig, valid_transform)


def transform(center, rotvec=(0.,0.,0.)):
    t=np.eye(4)
    t[:3,:3]=Rotation.from_rotvec(rotvec).as_matrix()
    t[:3,3]=center
    return t


class NativeEvidenceTests(unittest.TestCase):
    def test_same_snapshot_relative_invariant_to_global_gauge(self):
        a=transform([1.,2.,3.],[.2,-.3,.1])
        b=transform([1.3,2.4,3.5],[.4,.1,-.2])
        gauge=transform([9.,-3.,5.],[-.4,.3,.2])
        z=relative_from_snapshot(a,b)
        np.testing.assert_allclose(z,relative_from_snapshot(gauge@a,gauge@b),atol=1e-12)
        np.testing.assert_allclose(a@z,b,atol=1e-12)
        self.assertTrue(valid_transform(z))

    def test_dense_support_and_reprojection_gates(self):
        v,u=np.mgrid[:24,:32]
        coords=np.stack((u,v),axis=-1).astype(float)
        valid=np.ones((24,32),bool)
        target=coords.copy()
        weight=np.full((24,32,2),.9)
        depth=np.full((24,32),.25)
        good=dense_quality(coords,valid,target,weight,depth)
        self.assertTrue(good['accepted'])
        self.assertEqual(good['support'],24*32)
        self.assertAlmostEqual(good['source_depth_native_units'],4.)
        self.assertTrue(relative_gate(transform([.2,0,0]),[good])[0])
        self.assertFalse(relative_gate(transform([2.,0,0]),[good])[0])
        self.assertFalse(relative_gate(transform([0,0,0],[1.,0,0]),[good])[0])
        self.assertFalse(relative_gate(np.eye(4),[])[0]) # finite filler alone insufficient
        for weak in (weight*.01, weight*np.nan):
            self.assertFalse(dense_quality(coords,valid,target,weak,depth)['accepted'])
        self.assertFalse(dense_quality(coords,valid,target+4,weight,depth)['accepted'])
        self.assertFalse(dense_quality(coords,valid,target,weight,depth*0)['accepted'])
        corners=np.zeros_like(valid);corners[:14,:8]=True
        self.assertFalse(dense_quality(coords,corners,target,weight,depth)['accepted'])


if __name__=='__main__':unittest.main()
