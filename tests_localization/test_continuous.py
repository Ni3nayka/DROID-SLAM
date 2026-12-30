"""Deterministic state machine using independent mocked native/map measurements."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from localization.continuous.tracker import ContinuousTracker, ContinuousConfig
from localization.continuous.native import RelativeMeasurement
from localization.continuous.output import resolved
from localization.continuous.graph import GraphResult
from localization.continuous.geometry import ScaleAnchor, ScaleEstimate
from localization.fixed_map import Candidate
from localization.pose import PoseEstimate,PoseConfig
from localization.video import VideoSample
from test_continuous_native import transform

K=np.array([[100.,0,32.],[0,100.,32.],[0,0,1.]])


def image(code):
    v,u=np.mgrid[:64,:64]
    p=(20+code*15+((v//4+u//4)%2)*45).astype(np.uint8)
    return np.repeat(p[...,None],3,axis=-1)


def candidate(center):
    return Candidate(PoseEstimate.from_camera_pose(center,np.eye(3),'droid_fixed_map'),10.,
                     {'reason':'ok','reference_ids':[0,1],'dense_observations':400})


class MockNative:
    def __init__(self):
        self.generation=0;self.previous=None;self.calls=[];self.stats={};self.edge_stats={};self.weak=set()
    def reset(self):
        self.generation+=1;self.previous=None
    def measure(self,frame_id,bgr,K):
        code=int(round((int(bgr[0,0,0])-20)/15))
        pose=transform([.1*code,0,0]);previous=self.previous
        self.calls.append(frame_id);self.previous=(frame_id,pose)
        z=np.linalg.inv(previous[1])@pose if previous and frame_id not in self.weak else None
        return RelativeMeasurement(frame_id,self.generation,pose,previous[0] if previous else None,z,
                                   dict(accepted=z is not None,reason='ok' if z is not None else 'weak'))


class MockSolver:
    def __init__(self,solutions):
        self.solutions=solutions;self.stats={};self.parameters={};self.calls=[]
    def prepare(self,image,K):return int(round((int(image[0,0,0])-20)/15))
    def localize(self,query,prior,reference_ids=(),global_search=False):
        self.calls.append((query,global_search))
        answer=self.solutions.get(query)
        return [candidate(answer)] if answer is not None else [Candidate(None,0.,{'reason':'missing','reference_ids':[]})]


def scenario(solutions, config=ContinuousConfig()):
    reference=SimpleNamespace(disps=np.full((2,64,64),.25))
    solver=MockSolver(solutions);native=MockNative();db=Mock()
    db.localize.return_value=(candidate([0,0,0]).pose,'ok')
    return ContinuousTracker(solver,db,PoseConfig(),reference,native,config),db


def sample(i,t=None):return VideoSample(i,i*.04 if t is None else t,i,'1/25','pts',None,0)


class ContinuousTests(unittest.TestCase):
    def test_repeat_scale_bridge_confirmation_and_joint_output(self):
        # True native scale=2, with a small independently observed map offset on return.
        tracker,db=scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0],5:[1.08,.04,0],6:[1.28,.04,0]})
        codes=[0,0,1,1,2,3,3,4,5,5,6,6]
        for i,code in enumerate(codes):tracker.process(sample(i),image(code),K)
        rows=tracker.finish()
        self.assertEqual([r.index for r in rows],list(range(len(codes))))
        self.assertEqual(tracker.native.calls,[0,2,4,5,7,8,10])
        self.assertEqual(db.localize.call_count,1)
        self.assertEqual(rows[1].representative_frame,0)
        self.assertFalse(rows[1].direct)
        self.assertEqual(rows[5].status,'odometry')
        self.assertEqual(rows[6].status,'odometry')
        self.assertEqual(rows[8].status,'odometry')
        self.assertEqual(rows[9].status,'odometry')
        self.assertEqual(rows[10].status,'relocalized')
        self.assertEqual(rows[11].status,'localized');self.assertFalse(rows[11].direct)
        self.assertEqual(rows[10].recovery['confirmed_frames'],[8,10])
        self.assertEqual(tracker.stats['confirmed_recoveries'],1)
        self.assertTrue(tracker.graph_events[0]['accepted'],tracker.graph_events)
        np.testing.assert_array_equal(resolved(rows[6],tracker.by_frame)[1],rows[5].final)
        np.testing.assert_array_equal(resolved(rows[11],tracker.by_frame)[1],rows[10].final)
        self.assertNotEqual(float(rows[5].raw[0,3]),float(rows[5].final[0,3]))

    def test_single_candidate_duplicate_eof_does_not_confirm(self):
        tracker,db=scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0],4:[.8,0,0]})
        for i,code in enumerate([0,1,2,3,4,4,4]):tracker.process(sample(i),image(code),K)
        rows=tracker.finish()
        self.assertEqual(rows[-1].status,'odometry')
        self.assertEqual(tracker.last_direct.index,2)
        self.assertEqual(tracker.stats['confirmed_recoveries'],0)
        self.assertEqual(db.localize.call_count,1)

    def test_repeat_expiry_and_input_gap_do_not_refresh_or_confirm(self):
        tracker,db=scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0],3:[.6,0,0]})
        for i,t in enumerate([0.,.2,.4,.6,.8]):tracker.process(sample(i,t),image(0),K)
        self.assertEqual(tracker.native.calls,[0])
        self.assertEqual(tracker.records[3].status,'lost')
        self.assertEqual(tracker.records[3].reason,'repeat_expired')
        tracker.process(sample(5,1.5),image(0),K)
        self.assertFalse(tracker.records[-1].repeat)
        self.assertTrue(tracker.records[-1].generation>tracker.records[0].generation)
        self.assertEqual(tracker.records[-1].status,'lost')
        self.assertEqual(db.localize.call_count,1)

    def test_conflicting_second_candidate_cannot_confirm(self):
        tracker,_=scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0],4:[.8,0,0],5:[1.7,0,0]})
        for i in range(6):
            tracker.process(sample(i),image(i),K)
        self.assertEqual(tracker.stats['confirmed_recoveries'],0)
        self.assertEqual(tracker.last_direct.index,2)
        self.assertGreater(tracker.stats['provisional_conflicts'],0)
        self.assertEqual(tracker.records[-1].status,'odometry')

    def test_provisional_timeout_before_seed_and_bridge_limit(self):
        config=replace(ContinuousConfig(),max_bridge_edges=2,max_provisional_age_sec=.2)
        tracker,_=scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0],4:[.8,0,0],5:[1.,0,0]},config)
        for i,t in enumerate([0.,.04,.08,.12,.16,.50]):
            tracker.process(sample(i,t),image(i),K)
        self.assertEqual(tracker.records[4].status,'odometry')
        self.assertEqual(tracker.records[5].status,'lost')
        self.assertEqual(tracker.stats['confirmed_recoveries'],0)
        self.assertGreater(tracker.stats['provisional_expired'],0)

    def test_representative_comparison_accumulates_small_changes(self):
        tracker,_=scenario({0:[0,0,0]})
        a=image(0)
        b=a.copy();b[:,:32]+=1
        c=b.copy();c[:,:,]+=1
        for i,im in enumerate((a,b,c)):
            tracker.process(sample(i),im,K)
        self.assertEqual(tracker.native.calls,[0,2])
        self.assertTrue(tracker.records[1].repeat)
        self.assertFalse(tracker.records[2].repeat)

    def test_observable_scale_disagreement_rejects_pose_atomically(self):
        tracker,_=scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0],3:[.86,0,0]})
        for i in range(3):
            tracker.process(sample(i),image(i),K)
        model=tracker.scale_model
        history=tuple(tracker.scale_anchors)
        anchor=tracker.last_direct
        record=tracker.process(sample(3),image(3),K)
        self.assertEqual(record.scale_check['reason'],'observable_scale_disagreement')
        self.assertEqual(record.status,'lost')
        self.assertFalse(record.direct)
        self.assertIsNotNone(record.absolute_pose)
        self.assertIsNone(record.final)
        self.assertIs(tracker.last_direct,anchor)
        self.assertEqual(tuple(tracker.scale_anchors),history)
        self.assertIs(tracker.quarantine.model,model)
        self.assertIsNone(tracker.scale_model)
        self.assertFalse(tracker.graph_events)

    def test_scale_conflict_coherent_wrong_cluster_and_confirmed_recovery(self):
        solutions={0:[0,0,0],1:[.2,0,0],2:[.4,0,0],3:[.65,0,0],
                   4:[1.8,0,0],5:[2.,0,0],6:[2.2,0,0],7:[1.4,0,0],8:[1.6,0,0],9:[1.8,0,0]}
        tracker,db=scenario(solutions)
        for i in range(3):
            tracker.process(sample(i),image(i),K)
        trusted=tracker.last_direct
        history=tuple(tracker.scale_anchors)
        changed=ScaleEstimate(trusted.chain_id,4.,np.eye(3),np.zeros(3),
                              {'scale':4.,'fit_frames':[0,1],'held_out_frame':3})
        with patch('localization.continuous.tracker.fit_scale',return_value=changed):
            rejected=tracker.process(sample(3),image(3),K)
        self.assertTrue(rejected.recovery['map_relative_agreement']['agrees'])
        self.assertEqual(rejected.scale_check['reason'],'scale_change_incompatible')
        self.assertFalse(rejected.direct)
        self.assertEqual(rejected.status,'lost')
        for i,code in enumerate([4,4,5,6],4):
            row=tracker.process(sample(i),image(code),K)
            self.assertEqual(row.status,'lost')
            self.assertIs(tracker.last_direct,trusted)
            self.assertEqual(tuple(tracker.scale_anchors),history)
            self.assertIsNone(tracker.scale_model)
        self.assertTrue(tracker.records[5].repeat)
        self.assertEqual(tracker.records[7].recovery['reason'],'recovery_prior_motion_conflict')
        self.assertAlmostEqual(tracker.records[7].recovery['proposed_model']['scale'],2.)
        self.assertTrue(any(not c['agrees'] for c in tracker.records[7].recovery['motion_checks']))
        for i,code in enumerate([7,8,9],8):
            row=tracker.process(sample(i),image(code),K)
        self.assertEqual(row.status,'relocalized')
        self.assertEqual(row.recovery['confirmed_frames'],[8,9,10])
        self.assertTrue(all(c['agrees'] for c in row.recovery['motion_checks']))
        self.assertAlmostEqual(tracker.scale_model.scale,2.)
        self.assertIsNone(tracker.quarantine)
        self.assertEqual(tracker.stats['confirmed_recoveries'],1)
        self.assertFalse(tracker.graph_events[0]['accepted'])
        self.assertEqual(db.localize.call_count,1)
        self.assertTrue(all(global_search for _,global_search in tracker.solver.calls[-6:]))

    def test_expired_repeat_fails_closed(self):
        tracker,_=scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0]},replace(ContinuousConfig(),max_scale_age_sec=.12))
        for i,t in enumerate([0.,.04,.08,.16,.23]):
            tracker.process(sample(i,t),image(min(i,3)),K)
        self.assertEqual(tracker.records[3].status,'odometry')
        self.assertEqual(tracker.records[4].reason,'repeat_scale_expired')
        self.assertEqual(tracker.records[4].status,'lost')
        self.assertIsNone(tracker.scale_model)

    def test_expiry_requires_fresh_independently_searched_segment(self):
        config=replace(ContinuousConfig(),max_bridge_age_sec=.20)
        solutions={0:[0,0,0],1:[.2,0,0],2:[.4,0,0],3:[.65,0,0]}
        solutions.update({code:[.2*code+1.,0,0] for code in range(4,9)})
        tracker,_=scenario(solutions,config)
        for i in range(3):
            tracker.process(sample(i),image(i),K)
        trusted=tracker.last_direct
        changed=ScaleEstimate(trusted.chain_id,4.,np.eye(3),np.zeros(3),
                              {'scale':4.,'fit_frames':[0,1],'held_out_frame':3})
        with patch('localization.continuous.tracker.fit_scale',return_value=changed):
            tracker.process(sample(3),image(3),K)
        for i,t in enumerate([.16,.24,.36,.40,.44],4):
            row=tracker.process(sample(i,t),image(i),K)
        self.assertEqual(tracker.records[6].status,'lost')
        self.assertEqual(tracker.records[6].recovery['connection_transition'],'provisional_history_expired')
        self.assertEqual(row.status,'relocalized')
        self.assertEqual(row.recovery['confirmed_frames'],[6,7,8])
        self.assertTrue(row.recovery['requires_independent_segment'])
        self.assertNotEqual(row.segment_id,trusted.segment_id)
        self.assertFalse(tracker.graph_events[0]['accepted'])

    def test_graph_rejection_breaks_render_segment(self):
        tracker, _ = scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0],4:[.8,0,0],5:[1.,0,0]})
        with patch('localization.continuous.tracker.refine_graph',return_value=GraphResult({},dict(accepted=False,reason='graph_residual_conflict'))):
            for i,code in enumerate([0,1,2,3,4,5,5]):
                tracker.process(sample(i),image(code),K)
        rows=tracker.finish()
        self.assertEqual(rows[4].status,'odometry')
        self.assertEqual(rows[5].status,'relocalized')
        self.assertNotEqual(rows[4].segment_id,rows[5].segment_id)
        self.assertEqual(rows[6].segment_id,rows[5].segment_id)
        np.testing.assert_array_equal(rows[4].raw,rows[4].final)

    def test_new_generation_requires_three_distinct_confirmed_hypotheses(self):
        tracker,db=scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0],3:[.6,0,0]})
        tracker.process(sample(0,0.),image(0),K)
        for i,code in enumerate([1,1,2,3],1):
            tracker.process(sample(i,1.+i*.03),image(code),K)
        rows=tracker.finish()
        self.assertEqual([r.status for r in rows],['localized','lost','lost','lost','relocalized'])
        self.assertEqual(rows[-1].recovery['confirmed_frames'],[1,3,4])
        self.assertEqual(db.localize.call_count,1)
        self.assertAlmostEqual(tracker.scale_model.scale,2.)

    def test_weak_native_break_cannot_publish_predicted_pose(self):
        tracker,_=scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0]})
        tracker.native.weak={3}
        for i in range(4):tracker.process(sample(i),image(i),K)
        self.assertEqual(tracker.records[-1].status,'lost')
        self.assertIsNone(tracker.records[-1].final)
        self.assertIsNone(tracker.scale_model)


if __name__=='__main__':unittest.main()
