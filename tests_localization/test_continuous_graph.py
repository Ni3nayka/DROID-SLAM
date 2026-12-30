"""Independent positive scale and coupled SE(3) optimisation oracles."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from localization.continuous.geometry import ScaleAnchor, fit_scale, pose_difference, scaled_relative
from localization.continuous.graph import refine_graph
from test_continuous_native import transform


class ScaleGraphTests(unittest.TestCase):
    def test_scale_independent_third_and_degeneracy(self):
        odom=[transform(c,r) for c,r in [([0,0,0],[0,0,0]),([1,0,0],[.1,.2,0]),([1,1,.4],[.2,-.1,.3])]]
        A=Rotation.from_euler('xyz',[.3,.2,1.]).as_matrix();scale=2.5;b=np.array([4.,-3.,8.])
        mapped=[]
        for t in odom:
            m=np.eye(4);m[:3,:3]=A@t[:3,:3];m[:3,3]=scale*A@t[:3,3]+b;mapped.append(m)
        anchors=[ScaleAnchor(i,1,o,m,5.) for i,(o,m) in enumerate(zip(odom,mapped))]
        estimate=fit_scale(anchors[:2],anchors[2])
        self.assertIsNotNone(estimate)
        self.assertAlmostEqual(estimate.scale,2.5,places=8)
        np.testing.assert_allclose(estimate.rotation,A,atol=1e-8)
        np.testing.assert_allclose(estimate.translation,b,atol=1e-8)
        self.assertEqual(estimate.diagnostics['fit_frames'],[0,1]);self.assertEqual(estimate.diagnostics['held_out_frame'],2)
        wrong=mapped[2].copy();wrong[:3,3]+=5
        self.assertIsNone(fit_scale(anchors[:2],ScaleAnchor(2,1,odom[2],wrong,5.)))
        self.assertIsNone(fit_scale(anchors[:2],ScaleAnchor(2,2,odom[2],mapped[2],5.)))
        static=[ScaleAnchor(i,1,transform([0,0,0],[0,.1*i,0]),transform([0,0,0],[0,.1*i,0]),5.) for i in range(3)]
        self.assertIsNone(fit_scale(static[:2],static[2]))
        reverse=[ScaleAnchor(i,1,o,transform(-o[:3,3]),5.) for i,o in enumerate(odom)]
        self.assertIsNone(fit_scale(reverse[:2],reverse[2]))
        z=np.linalg.inv(odom[0])@odom[1];m=scaled_relative(z,scale)
        np.testing.assert_allclose(m,np.linalg.inv(mapped[0])@mapped[1],atol=1e-8)

    def test_real_joint_graph_depends_on_inner_edge(self):
        truth=[transform([0,0,0]),transform([.3,.1,0],[0,.05,.01]),
               transform([.6,.4,.1],[.02,.1,.03]),transform([.8,.7,.2],[.03,.15,.06])]
        raw={i:t.copy() for i,t in enumerate(truth)}
        raw[1][:3,3]+=[.08,-.06,.02];raw[2][:3,3]+=[-.03,.08,0]
        anchors={0:truth[0],3:truth[3]}
        edges=[(i,i+1,np.linalg.inv(truth[i])@truth[i+1]) for i in range(3)]
        first=refine_graph(raw,edges,anchors,1.)
        self.assertTrue(first.diagnostics['accepted'],first.diagnostics)
        self.assertLess(first.diagnostics['cost_after'],first.diagnostics['cost_before'])
        changed=[(a,b,z.copy()) for a,b,z in edges];changed[1][2][:3,3]+=[.09,.02,0]
        second=refine_graph(raw,changed,anchors,1.)
        self.assertTrue(second.diagnostics['accepted'],second.diagnostics)
        self.assertGreater(np.linalg.norm(first.poses[2][:3,3]-second.poses[2][:3,3]),.005)
        np.testing.assert_array_equal(first.poses[0],truth[0])
        self.assertFalse(refine_graph(raw,edges[:-1],anchors,1.).diagnostics['accepted'])
        self.assertFalse(refine_graph(raw,edges,{0:truth[0]},1.).diagnostics['accepted'])
        with patch('localization.continuous.graph.least_squares',side_effect=ValueError('bad')):
            self.assertFalse(refine_graph(raw,edges,anchors,1.).diagnostics['accepted'])


if __name__=='__main__':unittest.main()
