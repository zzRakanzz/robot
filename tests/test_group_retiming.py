"""Group reservations, partial-order timing and site selection."""
from itertools import combinations_with_replacement
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import numpy as np
import glueplan

B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    import sdk_group_retiming as gr
    import sdk_group_runtime as run
    from sdk_slack_overlap import _intersect


def node(name, t, index=1):
    return dict(robot_id=name,time_s=t,q7=[t]*7,event_code='PATH_SAMPLE',
                air_source_node_index=index,air_owner_id='air:'+name,glue_on=False)


class GroupTest(unittest.TestCase):
    def test_repair_checks_witness_then_enforces_every_other_pair(self):
        import types
        controls={'air_node_waits_s':{},'start_delays_s':{'y':.1}}
        proposals=[dict(robot_id='y',begin_s=1.,end_s=3.,delta_s=d,
                        air_node_waits_s={'y':{'e':{7:.5+d}}}) for d in [-.025,.025,.05]]
        screen=dict(status='conflict',time_s=2.,pair=['x','y'])
        states=lambda r,t:t
        def test_pair(a,x,b,y):
            return dict(status='conflict' if x==2. and y>2. else 'clear',lower_bound_m=.002)
        test_pair.results={}
        fake=types.SimpleNamespace(hold_shifts=lambda *a:proposals)
        with patch.dict(sys.modules,{'sdk_hold_shift':fake}),patch.object(run,'compose_execution',
             return_value={'original_events':[]}),patch.object(run,'_order_events',
             return_value=(dict(x=[],y=[]),dict(x=4.,y=4.),states,{'first':('x',0.,1.),'second':('y',3.,4.)})),patch.object(run,'delay_screen',
             side_effect=[dict(status='conflict',pair=['y','z']),dict(status='screen_clear')]) as check:
            revised,result,trace=run.repair_screen({},None,controls,{2:0.},test_pair,screen,
                deadline_s=float('inf'),precedences=[('first','second')])
        self.assertEqual(check.call_count,2)
        self.assertEqual(check.call_args.kwargs['precedences'],[('first','second')])
        self.assertEqual(trace['chosen']['delta_s'],.05)
        self.assertEqual(revised['air_node_waits_s'],{'y':{'e':{7:.55}}})
        self.assertEqual(result['status'],'screen_clear')
        self.assertEqual(controls['air_node_waits_s'],{})

    def test_delay_curve_matches_all_discrete_offsets(self):
        rng=np.random.default_rng(32)
        for count in [1,2,3,4]:
            for _ in range(7):
                blocks=[[(3*i,3*i+.7)]for i in range(count)]
                ref=[(3*i+j,3*i+j+.6) for i,j in enumerate(rng.uniform(0.,2.,count))]
                ticks=np.arange(0,2.125,.5)
                for jumps in (0,1,2):
                    def score(ds):
                        runs=[(a+d,b+d) for d,block in zip(ds,blocks)for a,b in block]
                        return sum(b-a for a,b in _intersect(runs,ref))
                    direct=max(score(t)for t in combinations_with_replacement(ticks,count)
                               if len(set(t))<=jumps+1)
                    value,decision=gr.best_offsets(blocks,ref,ticks,max_pauses=jumps)
                    self.assertAlmostEqual(value,direct)
                    self.assertAlmostEqual(value,score(decision))
                    self.assertEqual(sorted(decision),decision)
                    self.assertLessEqual(len(set(decision)),jumps+1)

    def test_joint_air_only(self):
        intervals={'x':[(0.,1.),(2.,4.)],'y':[(.5,1.5),(3.,4.)]}
        gaps=gr.shared_gaps(intervals,['x','y'])
        self.assertEqual(gaps,[(1.5,2.)])
        points={r:[node(r,1.55),node(r,1.9,2)] for r in intervals}
        points['y'][0]['glue_on']=True
        points['x'][1]['time_s']=1.81
        self.assertFalse(gr.waiting_sites(points,list(intervals),gaps))
        points['x'][1]['time_s']=1.91
        chosen=gr.waiting_sites(points,list(intervals),gaps)[0][2]
        self.assertEqual(len(chosen),1)
        self.assertIs(chosen[0]['x'],points['x'][1])

    def test_invert_pauses_and_preserve_pose(self):
        def state(r,t):return node(r,t)
        holds=[(node('A',3.),1.),(node('A',7.),2.)]
        def sample(t):return gr.retimed_state(state,'A',t,-.5,holds)
        self.assertEqual(sample(2.)['q7'][0],2.5)
        self.assertEqual(sample(3.)['phase'],'hold')
        self.assertEqual(sample(3.)['q7'][0],3.)
        self.assertEqual(sample(5.)['q7'][0],4.5)
        self.assertFalse(sample(9.)['glue_on'])
        self.assertEqual(sample(9.)['q7'][0],7.)
        self.assertEqual(sample(10.)['q7'][0],7.5)

    def test_network_selects_native_node_and_preserves_wait(self):
        old={'b':{'air:b':{'2':.7}}}
        early=node('b',1.)
        late=node('b',2.,2)
        p=dict(start_delays_s={'a':0.,'b':0.,'c':0.},group=['b'],
               changes=[(0.,1.,[(.5,2.5,[{'b':early},{'b':late}])])])
        ranker=SimpleNamespace(ranking_wall_s=0.)
        with patch.object(gr,'_site_cost',side_effect=[.7,.15]):
            controls,decisions=gr.choose_sites(p,{},old,None,ranker)
        self.assertEqual(decisions[0]['selected'],1)
        self.assertEqual(controls['air_node_waits_s']['b']['air:b'],{'2':1.7})
        self.assertEqual(old['b']['air:b'],{'2':.7})
        self.assertIsNone(gr.choose_sites(p,{},old,None,ranker,deadline_s=-1.))
        with self.assertRaises(ValueError):
            gr.add_wait(old,'b',dict(late,glue_on=True),1.)

    def test_roster_is_data_driven(self):
        for count in (3,4,5):
            names=list('abcde')[:count]
            times={r:([(2.,3.)]if r=='b'else[(1.,2.)]) for r in names}
            ends={r:(7. if r=='b'else 4.)for r in names}
            nodes={r:[] for r in names}
            proposals=gr.shifts(nodes,times,ends,{'b':1.},step_s=.5)
            self.assertEqual(proposals[0]['critical'],'b')
            self.assertEqual(proposals[0]['predicted_all_robot_s'],1.)
            self.assertEqual(proposals[0]['predicted_Cmax_s'],6.)
            self.assertEqual(set(proposals[0]['group']),set(names)-{'a','b'})
            self.assertEqual(gr.shifts(nodes,times,ends,{}),[])

    def test_rejects_noncritical_pair_conflict_and_order(self):
        spans={r:[(0.,1.)]for r in 'abc'}
        ends=dict(a=2.,b=3.,c=3.)
        bounds=dict(one=('a',2.,3.),two=('c',1.,2.))
        def state(r,t):return dict(robot_id=r,time_s=t)
        def oracle(a,x,b,y):
            if (a,b)==('b','c') and x['time_s']==3.:
                return dict(status='conflict',lower_bound_m=.004)
            return dict(status='clear',lower_bound_m=.020)
        oracle.results={}
        with patch.object(run,'compose_execution',return_value={}),patch.object(
             run,'_order_events',return_value=(spans,ends,state,bounds)):
            def screen(*order):
                return run.delay_screen({},None,{}, {2:1.,3:1.},oracle,deadline_s=float('inf'),
                                        step=.7,precedences=order)
            self.assertEqual(screen(('one','two'))['status'],'objective_or_precedence')
            conflict=screen()
            self.assertEqual((conflict['pair'],conflict['time_s']),(['b','c'],3.))

