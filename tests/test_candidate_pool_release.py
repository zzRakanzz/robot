"""Station candidate aggregation and witness-relative dispatch timing."""
import sys
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy
import unittest
import glueplan
B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),str(B.parents[1]/'realistic_station_20261104'),*sys.path]):
    from glueplan.route_pool import combine_route_candidates
    from schedule_current_execution import critical_release,align_release_slack
    from temporal_reservation_policy import shifted_conflict_times

class RoutePoolTest(unittest.TestCase):
    def source(self,name='a'):
        proof=dict(current_required_sampling_complete=True,body_shifts_m=[0.,-.001,.001],
                   thresholds_m=dict(body=.001,self=.001))
        return dict(schema='user_entry_mode_feedback/v1',profile_id='track',physical_components={'body':'sedan'},
            base_frames={'a':[],'b':[]},source_task_references={name:'original'},
            modes=[dict(mode_id=name,task_id=name,robot_id=name,body_self_verified=True,
                whole_process_reachable=True,source_points_and_order_unchanged=True,
                static_component=proof,accepted=True,joint_verified=True)],
            paths=[dict(robot_id='a',q7=[[0],[1]],air_path_id='edge',glue_on=[False,False],static_component=proof)],
            task_last_service_sequence={name:3})
    def test_merge_unique_edges_and_revoke_temporal_results(self):
        s=self.source();original=deepcopy(s)
        mixed=combine_route_candidates([s,self.source('b'),s])
        self.assertEqual(s,original)
        self.assertEqual([r['task_id']for r in mixed['modes']],['a','b'])
        self.assertEqual(len(mixed['paths']),1)
        self.assertFalse(any(r['accepted'] or r['joint_verified']for r in mixed['modes']))
        self.assertNotIn('task_last_service_sequence',mixed)
    def test_new_geometry_rail_tool_and_process_never_reuse_stale_results(self):
        for key,val in [('physical_components',{'tool':'other'}),('profile_id','new'),
                ('base_frames',{'a':[1.]}),('source_task_references',{'a':'new'})]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                combine_route_candidates([self.source(),dict(self.source(),**{key:val})])
    def test_reject_invalid_air_and_inconsistent_paths(self):
        for key,val in [('q7',[[1],[2]]),('glue_on',[False,True]),('glue_on',[])]:
            candidate=self.source()
            candidate['paths'][0][key]=val
            with self.assertRaises(ValueError):
                combine_route_candidates([self.source(),candidate])
    def test_equal_edge_two_observation_files_keeps_whole_first_receipt(self):
        left=self.source()
        right=self.source('b')
        for src,name in [(left,'first'),(right,'second')]:
            src['paths'][0]['static_component']['observation_file']=name
            src['paths'][0]['receipt']=dict(observations=[name])
        pool=combine_route_candidates([left,right])
        self.assertEqual(len(pool['paths']),1)
        e=pool['paths'][0]
        self.assertEqual(e['receipt']['observations'],['first'])
        self.assertEqual(e['static_component']['observation_file'],'first')
        right['paths'][0]['tool_symbol']='other'
        with self.assertRaises(ValueError):
            combine_route_candidates([left,right])

    def test_reject_partial(self):
        s=self.source()
        s['modes'][0]['static_component']['current_required_sampling_complete']=False
        with self.assertRaises(ValueError):
            combine_route_candidates([s])
    def test_align_independent_arms_without_extending_cycle(self):
        events=[]
        for r,t in [('one',0.),('two',2.),('three',2.),('four',2.)]:
            for code,time in [('DISPENSE_START',t),('DISPENSE_END',t+1)]:
                events.append(dict(event_code=code,time_s=time,robot_id=r))
        base={'one':1.,'two':3.,'three':3.,'four':3.}
        ready=dict(common_clock=dict(Cmax_s=3.,original_events=events),
                   start_delays_s=dict.fromkeys(base,0.))
        choices=align_release_slack(ready,base)
        self.assertEqual(len(choices),1)
        self.assertEqual(choices[0]['delays']['one'],2.)
        self.assertEqual(choices[0]['gain_all_s'],1.)
        self.assertEqual(choices[0]['gain_two_s'],0.)
        self.assertEqual(align_release_slack(ready,dict(base,one=3.)),[])

    def test_resume_forecasts_bound_the_time_shift_without_future_witnesses(self):
        f=shifted_conflict_times
        self.assertEqual(f(3.,0.,10.,.3),())
        self.assertEqual(f(3.,7.,4.,.3), (3.5,4.))
        self.assertEqual(f(1.,60.,100.,.3)[-1],61.)
        self.assertLessEqual(len(f(1.,60.,100.,.3)),8)

    def test_project_relative_delay_onto_incumbent(self):
        t=dict(candidate_index=3,pair_result=dict(status='conflict',witness=dict(robot_a='b',robot_b='a')),
            start_delays_s={'a':4.,'b':3.})
        current=dict(start_delays_s={'a':6.,'b':1.})
        p=critical_release([t],current,{'a':5.,'b':1.})
        self.assertEqual(p['delays'],{'a':4.,'b':1.})
        self.assertEqual(p['conflict_source'],3)
        self.assertEqual(current['start_delays_s']['a'],6.)
        self.assertIsNone(critical_release([t],dict(current,air_node_waits_s={'a':{'entry':{'0':3.}}}),{'a':5.,'b':1.}))
        self.assertIsNone(critical_release([dict(t,pair_result=dict(status='pending'))],current,{'a':5.,'b':1.}))
        delayed=dict(t,start_delays_s=p['delays'])
        self.assertEqual(critical_release([t,delayed],current,{'a':5.,'b':1.})['delays']['a'],5.)
        clear=dict(delayed,pair_result=dict(status='sampled_pair_clear'))
        self.assertIsNone(critical_release([t,clear],current,{'a':5.,'b':1.}))

