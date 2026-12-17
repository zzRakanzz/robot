from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys, unittest
from types import SimpleNamespace
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

def fixture(count=4):
    events=[];starts={f'arm_{i}':float(i+1)for i in range(count)}
    for robot,start in starts.items():
        for code,t,meta in [('PATH_SAMPLE',start-.2,dict(air_owner_id='entry:'+robot,
                air_source_node_index=7,glue_on=False)),
                ('DISPENSE_START',start,{}),('DISPENSE_END',start+4.,{}),
                ('EXECUTION_END',12.,{})]:
            events.append(dict(robot_id=robot,event_code=code,time_s=t,sequence=len(events)+1,
                seam_id='route_'+robot,owner_id='mode_'+robot,tool_symbol='port45',**meta))
    return dict(native_request=dict(shared_profile=dict(robots={r:{}for r in starts})),
        common_clock=dict(original_events=events,Cmax_s=12.,clock_sha256='numeric_source'),
        start_delays_s={r:0. for r in starts},air_node_waits_s={})

class LocalProcessingAlignmentTests(unittest.TestCase):
    def propose(self,execution,**options):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from sdk_slack_overlap import propose_local_processing_alignment
            return propose_local_processing_alignment(execution,**options)

    def test_tail_credit_funds_local_alignment_without_moving_initial_release(self):
        for count in (2,3,5):
            e=fixture(count)
            for i in range(count-1):
                r='arm_'+str(i);credit=float(count-1-i)
                e['air_node_waits_s'].setdefault(r,{})['exit:'+r]={'2':credit}
                e['common_clock']['original_events'].append(dict(robot_id=r,event_code='WAIT_START',
                    time_s=float(i+5.2),sequence=100+i,glue_on=False,air_owner_id='exit:'+r,air_source_node_index=2))
            before=deepcopy(e)
            proposals=self.propose(e,completion_bound_s=12.,minimum_overlap_s=3.5)
            self.assertTrue(proposals)
            p=proposals[0]
            self.assertEqual(p['start_delays_s'],e['start_delays_s'])
            self.assertLessEqual(p['predicted_Cmax_s'],12.)
            self.assertGreaterEqual(p['predicted_all_robot_processing_s'],3.5)
            self.assertTrue(p['wait_credit_redistribution'])
            for r,owners in p['air_node_waits_s'].items():
                added=owners.get('entry:'+r,{}).get('7',0.)
                before_credit=e['air_node_waits_s'].get(r,{}).get('exit:'+r,{}).get('2',0.)
                after_credit=owners.get('exit:'+r,{}).get('2',0.)
                self.assertAlmostEqual(added,before_credit-after_credit)
            self.assertEqual(e,before)

    def test_local_wait_recovers_four_arm_processing_without_late_release(self):
        e=fixture();before=deepcopy(e)
        proposals=self.propose(e,completion_bound_s=15.,minimum_overlap_s=3.5)
        self.assertTrue(proposals)
        p=proposals[0]
        self.assertEqual(p['start_delays_s'],e['start_delays_s'])
        # Independently replay the selected endpoint waits. All four complete
        # original process intervals must overlap, not only the target starts.
        spans=[]
        for i,robot in enumerate(sorted(e['start_delays_s'])):
            wait=p['air_node_waits_s'].get(robot,{}).get('entry:'+robot,{}).get('7',0.)
            spans.append((i+1+wait,i+5+wait))
        overlap=min(b for a,b in spans)-max(a for a,b in spans)
        self.assertGreaterEqual(overlap,3.5)
        self.assertAlmostEqual(overlap,p['predicted_all_robot_processing_s'])
        self.assertEqual(p['predicted_Cmax_s'],15.)
        self.assertFalse(p['accepted']);self.assertTrue(p['requires_new_all_pair_check'])
        self.assertEqual(e,before)

    def test_no_shared_window_within_completion_bound_is_not_called_feasible(self):
        self.assertEqual(self.propose(fixture(),completion_bound_s=12.,minimum_overlap_s=3.5),[])

    def test_input_roster_and_prior_waits_are_preserved(self):
        for count in(2,3,5):
            e=fixture(count);e['air_node_waits_s']={'arm_0':{'entry:arm_0':{'7':.5}}}
            proposals=self.propose(e,completion_bound_s=20.,minimum_overlap_s=3.5)
            self.assertTrue(proposals)
            for p in proposals:
                self.assertEqual(len(p['selected_tasks']),count)
                self.assertGreaterEqual(p['air_node_waits_s']['arm_0']['entry:arm_0']['7'],.5)

    def test_no_air_hold_position_means_no_local_repair(self):
        e=fixture();e['common_clock']['original_events']=[v for v in e['common_clock']['original_events']if v['event_code']!='PATH_SAMPLE']
        self.assertEqual(self.propose(e,completion_bound_s=15.,minimum_overlap_s=2.),[])

    def test_normal_scheduler_recovers_numeric_rejection_but_rejects_collision(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            import schedule_current_execution as core
            from test_neural_common_clock import conflicting
            def compose(*args,start_delays_s=None,air_node_waits_s=None,**kwargs):
                e=fixture();delays=start_delays_s or{};waits=air_node_waits_s or{}
                for v in e['common_clock']['original_events']:
                    r=v['robot_id'];v.update(q7=[0.],phase='air',glue_on=False)
                    v['time_s']+=delays.get(r,0.)
                    if v['event_code']!='PATH_SAMPLE':
                        v['time_s']+=waits.get(r,{}).get('entry:'+r,{}).get('7',0.)
                clock=e['common_clock'];clock.update(Cmax_s=max(v['time_s']for v in clock['original_events']),profile_id='test')
                return dict(e,original_events=clock['original_events'],Cmax_s=clock['Cmax_s'],
                    start_delays_s=delays,air_node_waits_s=waits,selected_bridge_path_ids=[])
            conflict=dict(status='conflict',all_pairs_checked=False,checked_pairs=1,
                witness=dict(robot_a='arm_0',robot_b='arm_1',time_s=1.,
                    state_a=dict(owner_id='entry:arm_0',phase='air'),
                    state_b=dict(owner_id='entry:arm_1',phase='air')))
            roster=tuple(f'arm_{i}'for i in range(4))
            with patch.object(core,'compose_execution',side_effect=compose), \
                    patch.object(core,'check_original_time_screen',return_value=conflict):
                result=core.schedule_execution(dict(robot_chains={r:[dict(task_id='route_'+r)]for r in roster}),[],
                    SimpleNamespace(robot_ids=roster,profile_id='test'),SimpleNamespace(results={},queries=0,reused=0),
                    max_candidates=2,minimum_all_robot_processing_overlap_s=3.5,makespan_bound_s=15.)
            self.assertEqual(result['trials'][0]['pair_result']['status'],'required_processing_overlap_not_met')
            local=result['local_processing_alignment'][0]
            self.assertEqual(local['geometry_status'],'conflict')
            self.assertAlmostEqual(local['predicted_all_robot_processing_s'],local['actual_all_robot_processing_s'])
            self.assertFalse(result['pair_schedule_verified'])

if __name__=='__main__':unittest.main()
