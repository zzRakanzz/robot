"""Exercise neural ordering through the normal common-clock repair scheduler."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys,unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
sys.path.insert(0,str(B))
import schedule_current_execution as core
sys.path.pop(0)


class Ranker:
    def __init__(self,preferred):self.preferred=preferred;self.calls=[]
    def __call__(self,components,parent,proposal):
        source=proposal['repair_source'];self.calls.append(deepcopy(proposal))
        return dict(collision_risk_score=.01 if source['yielding_robot']==self.preferred else .9,
                    model_sha256='controlled_order_test',physical_acceptance_claimed=False)
    def summary(self):return dict(ranked_proposals=len(self.calls))


def compose(components,bridges,profile,*,start_delays_s=None,air_node_waits_s=None,**kwargs):
    events=[];delays=start_delays_s or{}
    for robot in profile.robot_ids:
        owner='air:'+robot+':task'
        for code,t,node in(('PATH_SAMPLE',0.,0),('PATH_SAMPLE',.5,1),('AIR_MOVE_END',1.,None),
                            ('DISPENSE_START',1.,None),('DISPENSE_END',2.,None),('EXECUTION_END',3.,None)):
            row=dict(robot_id=robot,event_code=code,time_s=t+delays.get(robot,0.),sequence=len(events),
                owner_id=owner,seam_id='task',q7=[0.],tool_symbol='port',glue_on=False,phase='air')
            if node is not None:row.update(air_source_node_index=node,air_owner_id=owner)
            events.append(row)
    state={r:dict(q7=[0.],owner_id='air:'+r+':task',phase='air',tool_symbol='port',glue_on=False)
           for r in profile.robot_ids}
    bound=max(e['time_s']for e in events)
    clock=dict(original_events=events,Cmax_s=bound,profile_id='test',clock_sha256='clock'+str(delays),
               rows=[dict(time_s=t,robots=state)for t in(0.,.5,.75,1.,2.,3.)])
    return dict(common_clock=clock,original_events=events,Cmax_s=bound,air_node_waits_s=air_node_waits_s or{},
                start_delays_s=delays)


def conflicting(clock,oracle,**kwargs):
    return dict(status='conflict',all_pairs_checked=False,checked_pairs=1,
        witness=dict(robot_a='a',robot_b='b',time_s=.75,
            state_a=dict(owner_id='air:a:task',phase='air',q7=[0.],tool_symbol='port',glue_on=False),
            state_b=dict(owner_id='air:b:task',phase='air',q7=[0.],tool_symbol='port',glue_on=False)))


class ClearHoldOracle:
    results={};queries=0;reused=0
    def __init__(self,ranker):self.ranker=ranker
    def __call__(self,*args):
        if any(s.get('phase')=='hold'for s in(args[1],args[3])) and not hasattr(self.ranker,'ranked_before_first_hold'):
            self.ranker.ranked_before_first_hold=len(self.ranker.calls)
        return dict(status='clear',lower_bound_m=1.)


class NeuralCommonClockTests(unittest.TestCase):
    def test_common_progress_release_hints_are_not_rounded_to_the_search_grid(self):
        delays={'a':.01317,'b':.03719}
        components=dict(robot_chains={'a':[{}],'b':[{}]},start_delay_hints_s=[delays],
            start_delay_hint_sources=[dict(type='shared_progress_air_retiming',exact_release_times=True)])
        with patch.object(sys,'path',[str(B),*sys.path]), \
                patch.object(core,'compose_execution',side_effect=compose), \
                patch.object(core,'check_original_time_screen',return_value=dict(status='screen_clear')), \
                patch.object(core,'check_pairs',return_value=dict(status='sampled_pair_clear',
                    all_pairs_checked=True,checked_pairs=6,minimum_lower_bound_m=1.)):
            result=core.schedule_execution(components,[],SimpleNamespace(robot_ids=('a','b'),profile_id='test'),
                ClearHoldOracle(Ranker('a')),max_candidates=1,prefer_timing_hints=True)
        self.assertEqual(result['trials'][0]['start_delays_s'],delays)
        self.assertTrue(result['trials'][0]['exact_release_times'])
        self.assertTrue(result['pair_schedule_verified'])
        events=result['selected_execution']['common_clock']['original_events']
        for r in delays:
            on=next(e for e in events if e['robot_id']==r and e['event_code']=='DISPENSE_START')
            self.assertEqual(on['time_s'],1.+delays[r])

    def run_scheduler(self,preferred):
        ranker=Ranker(preferred)
        with patch.object(sys,'path',[str(B),*sys.path]), \
             patch.object(core,'compose_execution',side_effect=compose), \
             patch.object(core,'check_original_time_screen',side_effect=conflicting):
            result=core.schedule_execution(dict(robot_chains={'a':[{}],'b':[{}]}),[],
                SimpleNamespace(robot_ids=('a','b'),profile_id='test'),ClearHoldOracle(ranker),
                max_candidates=6,proposal_ranker=ranker)
        return result,ranker

    def test_network_changes_normal_scheduler_repair_order(self):
        for preferred in('a','b'):
            result,ranker=self.run_scheduler(preferred)
            self.assertTrue(ranker.calls)
            repairs=[trial for trial in result['trials']if trial['phase']=='local_air_node_coordination']
            self.assertTrue(repairs)
            self.assertEqual(repairs[0]['repair_source']['robot_id'],preferred)
            self.assertEqual(result['temporal_neural_ranking']['ranked_proposals'],len(ranker.calls))
            self.assertIn('actual_counterexample',ranker.calls[0]['repair_source'])
            self.assertGreater(ranker.ranked_before_first_hold,0)

    def test_low_neural_risk_cannot_accept_native_conflict(self):
        result,ranker=self.run_scheduler('b')
        self.assertFalse(result['pair_schedule_verified'])
        self.assertFalse(result['accepted']);self.assertFalse(result['joint_verified'])
        self.assertNotIn('selected_execution',result)

    def test_short_cycle_family_is_not_delayed_by_hint_insertion_order(self):
        ranker=Ranker('b')
        with patch.object(sys,'path',[str(B),*sys.path]), \
             patch.object(core,'compose_execution',side_effect=compose), \
             patch.object(core,'check_original_time_screen',side_effect=conflicting):
            result=core.schedule_execution(dict(robot_chains={'a':[{}],'b':[{}]},
                start_delay_hints_s=[{'a':100.,'b':100.},{'a':1.,'b':1.}]),[],
                SimpleNamespace(robot_ids=('a','b'),profile_id='test'),ClearHoldOracle(ranker),
                max_candidates=8,proposal_ranker=ranker)
        repairs=[t for t in result['trials']if t['phase']=='local_air_node_coordination']
        self.assertTrue(repairs)
        # Insertion order puts the 103-second family first. With the same
        # service count, the shorter actual proposal must get the next check.
        self.assertLess(repairs[0]['Cmax_s'],100.)
        self.assertEqual(repairs[0]['start_delays_s'],{'a':0.,'b':0.})


if __name__=='__main__':unittest.main()
