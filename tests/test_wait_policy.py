"""Counterfactual predictions prioritize actions; only new pose checks reject a move."""
from pathlib import Path
from unittest.mock import patch
import unittest
import sys
import numpy as np
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from sdk_wait_policy import rank, predict, check_changed_interval, local_features, sections
    from sdk_wait_policy import reservation_scores, point_logits
    from sdk_group_runtime import _shift_objective


class WaitPolicyTest(unittest.TestCase):
    def test_point_reuse_preserves_all_original_action_scores(self):
        with np.load(B/'neural_temporal/shift_priority.npz') as f:
            w=dict(f)
        for count in (7,8,31,42):
            x=np.random.default_rng(count).normal(size=(18,count,9))*w['scale']+w['mu']
            scores,priority=reservation_scores(w,x)
            reference=np.stack([predict(w,x[:,i:i+7]) for i in range(count-6)],axis=1)
            np.testing.assert_allclose(scores,reference.min(axis=1),atol=1.e-6)
            np.testing.assert_array_equal(priority,np.argsort(point_logits(w,x),axis=1,kind='stable'))

    def test_priority_never_skips_boundaries_or_other_arms(self):
        for delta in (-1.337,1.212,.25):
            calls=[]
            def check(a,x,b,y):
                calls.append((b,y))
                return dict(status='clear')
            check.results={}
            begin,end,center,step=.013,5.317,2.167,.025
            screen=dict(pair=['A','B'],time_s=center)
            move=dict(robot_id='A',begin_s=begin,end_s=end,delta_s=delta,
                      priority_offsets=list(range(15,-16,-1)))
            clocks={'A':6.,'B':6.,'C':6.,'D':6.}
            mem={'A':[(2.5,'C',2.75),(1.5,'B',1.75)]}
            result=check_changed_interval(move,screen,lambda r,t:t,clocks,check,mem,
                                          deadline_s=float('inf'),step=step)
            grid={begin,end}|{i*step for i in range(1,213)}|{center+.05*i for i in range(-15,16)}
            expected={(r,t) for r in 'BCD' for t in grid}
            self.assertEqual(result['status'],'interval_screen_clear')
            self.assertEqual(len(calls),len(expected))
            self.assertEqual(set(calls),expected)

    def test_late_peer_can_veto_after_all_risk_probes_clear(self):
        def check(a,x,b,y):
            return dict(status='conflict' if b=='C' and y==7.431 else 'clear',lower_bound_m=0.)
        check.results={}
        move=dict(robot_id='A',begin_s=.23,end_s=7.431,delta_s=1.4,priority_offsets=list(range(-15,16)))
        args=(move,dict(pair=['A','B'],time_s=2.),lambda r,t:t,dict(A=8.,B=8.,C=8.),check,{})
        result=check_changed_interval(*args,deadline_s=float('inf'))
        self.assertEqual((result['status'],result['peer'],result['time_s']),('conflict','C',7.431))
        self.assertEqual(check_changed_interval(*args,deadline_s=0.)['status'],'pending')

    def test_same_progress_is_requeried_at_new_time(self):
        calls=[]
        def check(a,x,b,y):
            calls.append((x,y))
            return dict(status='conflict' if x==2. and y==3. else 'clear',lower_bound_m=0.)
        check.results={}
        change=dict(robot_id='A',begin_s=0.,end_s=5.,delta_s=1.,priority_offsets=[0])
        memory={'A':[(2.25,'B',2.)]}
        hit=check_changed_interval(change,dict(pair=['A','B'],time_s=1.5),lambda r,t:t,
                                   dict(A=6.,B=6.),check,memory,deadline_s=float('inf'))
        self.assertTrue(hit['progress_probe'])
        self.assertEqual(calls,[(1.25,2.25),(2.,3.)])

    def test_order_priority_is_cost_then_score_above_threshold(self):
        self.assertEqual(rank([1.,.6,.9,.3,-1.],[.5,-.125,.125,.01,-.3],.5).tolist(),[2,1,0,3,4])

    def test_loaded_filters_match_explicit_temporal_convolution(self):
        with np.load(B/'neural_temporal/shift_priority.npz') as f:
            w=dict(f)
        x=np.random.default_rng(61).normal(size=(4,7,9))*w['scale']+w['mu']
        features=(x-w['mu'])/w['scale']
        expected=[]
        for sample in features:
            a=np.maximum(sample@w['0_weight'][:,:,0].T+w['0_bias'],0)
            b=np.pad(a,((1,1),(0,0)))
            z=[]
            for i in range(7):
                c=np.sum(w['2_weight']*b[i:i+3].T,axis=(1,2))+w['2_bias']
                z.append((w['4_weight'][0,:,0]@np.maximum(c,0))+w['4_bias'][0])
            expected.append(-np.log(np.sum(np.exp(-np.array(z)))))
        np.testing.assert_allclose(predict(w,x),expected,atol=1.e-4)

    def test_reference_frame_does_not_change_features(self):
        pts=np.random.default_rng(99).normal(size=(150,3))*[1.,.2,.1]
        shape=sections(pts)
        transforms=np.tile(np.eye(4)[:3],(2,2,3,1,1))[:,:,:2]
        transforms[...,0,:,3]=[.4,.8,.1]
        rot=np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
        y=rot@transforms
        y[...,:3,3]+=[-1.7,1.,3.]
        np.testing.assert_allclose(local_features(y,shape,shape),local_features(transforms,shape,shape),atol=1.e-10)

    def test_no_critical_overlap_loss_and_no_broken_precedence(self):
        move=dict(robot_id='b',delta_s=.5,begin_s=1.,end_s=4.)
        windows={'a':[(2.,3.)],'b':[(2.,3.)],'c':[(3.1,3.5)]}
        bounds={'j':('b',2.,3.),'k':('c',3.1,3.5)}
        self.assertIsNone(_shift_objective(move,windows,bounds,{2:1.,3:0.},()))
        self.assertIsNone(_shift_objective(move,windows,bounds,{2:0.,3:0.},[('j','k')]))
        self.assertEqual(_shift_objective(move,windows,bounds,{2:0.,3:0.},()),0.)

    def test_feedback_rechecks_new_poses_including_other_peers(self):
        cache={}
        calls=[]
        def check(a,x,b,y):
            calls.append((a,x,b,y))
            conflict=b=='C' and abs(y-1.)<1e-8 and x<1.
            return dict(status='conflict' if conflict else 'clear',lower_bound_m=.002 if conflict else .01)
        check.results={}
        def attempt(delta):
            return check_changed_interval(dict(robot_id='A',begin_s=0.,end_s=5.,delta_s=delta),
                dict(pair=['A','B'],time_s=3.),lambda r,t:t,{'A':6.,'B':6.,'C':6.},check,cache,
                deadline_s=float('inf'))
        self.assertEqual(attempt(.25)['peer'],'C')
        self.assertTrue(attempt(.5)['repeated_witness'])
        self.assertEqual(calls[-1],('A',.5,'C',1.))
        self.assertEqual(attempt(-.25)['status'],'interval_screen_clear')
        self.assertIn(('A',1.25,'C',1.),calls)

