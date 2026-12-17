"""Arrival ordering reaches real sampled distance checks, including idle arms."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import math,sys,unittest
import numpy as np
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    import reservation_progress_feedback as feedback
    import sdk_arrival_feedback as arrivals
    import temporal_reservation_policy as policy


def station_fixture(count=3):
    robots=('a','b',*('idle'+str(i)for i in range(count-2)))
    profile=SimpleNamespace(robot_ids=robots,profile_id='analytic_crossing')
    def position(robot,at,delay):
        if robot=='a':return [min(1.,max(-1.,at-delay-1.)),0.]
        if robot=='b':
            y=10. if at<.9 or at>1.3 else 10.*(1.-at)/.1 if at<1. else 0. if at<=1.15 else 10.*(at-1.15)/.15
            return [0.,y]
        return [20.+robots.index(robot),20.]
    def compose(components,bridges,active_profile,*,start_delays_s,air_node_waits_s=None,**kwargs):
        waits=air_node_waits_s or{};delay=waits.get('a',{}).get('entry:a',{}).get('0',0.)
        end=6.;events=[];chains={}
        def state(robot,at):
            own_delay=delay if robot=='a'else 0.
            on=robot in('a','b')and 3.+own_delay<=at<4.+own_delay
            return dict(q7=position(robot,at,delay),tool_symbol='port',glue_on=on,
                seam_id='t'+robot if robot in('a','b')else None,
                owner_id='air_wait:entry:a:0'if robot=='a'and at<delay else 'path:'+robot,
                phase='hold'if robot=='a'and at<delay else'process'if on else'air')
        for robot in robots:
            own_delay=delay if robot=='a'else 0.
            finish=5.+delay if robot=='a'else 6.
            specifications=[(0.,'PATH_SAMPLE'),(finish,'EXECUTION_END')]
            if robot in('a','b'):specifications.extend([(3.+own_delay,'DISPENSE_START'),(4.+own_delay,'DISPENSE_END')])
            if robot=='a'and delay:specifications.extend([(0.,'WAIT_START'),(delay,'WAIT_END')])
            for at,code in specifications:
                row=dict(state(robot,at),robot_id=robot,time_s=at,event_code=code,sequence=len(events))
                if code=='PATH_SAMPLE':row.update(air_source_node_index=0,air_owner_id='entry:'+robot)
                if code.startswith('WAIT_'):row.update(owner_id='air_wait:entry:a:0',air_owner_id='entry:a',air_source_node_index=0,glue_on=False)
                events.append(row)
        samples=sorted({i*.025 for i in range(math.ceil(end/.025))}|{end,.9,1.,1.15,1.3,delay,delay+2.}|{e['time_s']for e in events})
        for robot in robots:
            chains[robot]=dict(original_clock_nodes=[dict(state(robot,at),time_s=at)for at in samples],completion_time_s=5.+delay if robot=='a'else 6.)
        clock=dict(original_events=events,Cmax_s=end,clock_sha256='analytic:'+str(delay),
            profile_id=profile.profile_id,robot_ids=list(robots),rows=[dict(time_s=at,robots={r:state(r,at)for r in robots})for at in samples])
        return dict(common_clock=clock,command_chains=chains,original_events=events,Cmax_s=end,
            start_delays_s=start_delays_s,air_node_waits_s=waits,execution_component_run_id='run')
    zero={r:0. for r in robots}
    original=compose({},[],profile,start_delays_s=zero)
    witness=dict(time_s=1.,robot_a='a',robot_b='b',
        state_a=next(row['robots']['a']for row in original['common_clock']['rows']if row['time_s']==1.),
        state_b=next(row['robots']['b']for row in original['common_clock']['rows']if row['time_s']==1.))
    parent=dict(Cmax_s=6.,clock_sha256='parent',start_delays_s=zero,air_node_waits_s={},pair_result=dict(status='conflict',witness=witness))
    components=dict(run_id='run',robot_chains={r:[dict(task_id='t'+r)]if r in('a','b')else[]for r in robots})
    targets={r:dict(task_id='t'+r)for r in('a','b')}
    def proposal(delay):
        return dict(label=delay,start_delays_s=zero,air_node_waits_s={'a':{'entry:a':{'0':delay}}},predicted_Cmax_s=6.,
            repair_source=dict(type='processing_window_retained_air_feedback',yielding_robot='a',reserved_robot='b',
                actual_parent_clock_sha256='parent',actual_counterexample=witness))
    return components,profile,parent,targets,compose,[proposal(.1),proposal(.5)]


class PointGeometry:
    def __init__(self):self.queries=0;self.reused=0;self.results={}
    def __call__(self,a,sa,b,sb):
        self.queries+=1
        gap=math.dist(sa['q7'],sb['q7'])
        return dict(status='clear'if gap>.05 else'conflict',lower_bound_m=gap)


class ControlledRisk:
    def __init__(self,preferred):self.preferred=preferred;self.calls=[]
    def __call__(self,components,parent,proposal):
        self.calls.append(proposal['label'])
        return dict(collision_risk_score=.001 if proposal['label']==self.preferred else .99,
            model_sha256='controlled_order_only',physical_acceptance_claimed=False)
    def summary(self):return dict(ranked_proposals=len(self.calls))


class NeuralArrivalFeedbackTests(unittest.TestCase):
    def run_repair(self,preferred,count=3):
        components,profile,parent,targets,compose,proposals=station_fixture(count)
        ranker=ControlledRisk(preferred);geometry=PointGeometry()
        with patch.object(sys,'path',[str(B),*sys.path]), \
                patch.object(feedback,'compose_execution',side_effect=compose), \
                patch.object(arrivals,'arrival_feedback_proposals',return_value=proposals), \
                patch.object(feedback,'balanced_proposed_repairs',return_value=[]):
            result=feedback.schedule_reserved_processing_feedback(components,profile,geometry,seed_trial=parent,
                selected_tasks=targets,makespan_bound_s=6.,max_candidates=1,minimum_all_robot_processing_overlap_s=.4,
                proposal_ranker=ranker)
        return result,ranker

    def test_arrival_ranking_selects_a_clear_clock_before_a_conflicting_one(self):
        for count in(2,3,5):
            result,ranker=self.run_repair(.5,count)
            self.assertEqual(ranker.calls,[.1,.5])
            self.assertTrue(result['pair_schedule_verified'])
            clock=result['selected_execution']['common_clock']
            self.assertEqual(result['selected_pair_result']['checked_pairs'],len(clock['rows'])*count*(count-1)//2)
            self.assertEqual(result['trials'][0]['air_node_waits_s']['a']['entry:a']['0'],.5)
            self.assertIn('temporal_neural_ranking',result['trials'][0]['repair_source'])
            self.assertFalse(result['accepted']);self.assertTrue(result['static_sampling_completion_required'])

    def test_a_confident_network_score_does_not_accept_a_crossing(self):
        result,ranker=self.run_repair(.1)
        self.assertEqual(ranker.calls,[.1,.5])
        self.assertFalse(result['pair_schedule_verified'])
        self.assertIsNone(result['selected_execution'])
        self.assertEqual(result['trials'][0]['pair_result']['status'],'conflict')
        self.assertFalse(result['accepted']);self.assertFalse(result['joint_verified'])

    def test_dynamic_side_service_does_not_discard_any_arrival(self):
        components,_,parent,_,_,proposals=station_fixture()
        third=deepcopy(proposals[1]);third['label']=.7;third['repair_source']['yielding_robot']='b'
        attempts={};ranker=ControlledRisk(.7)
        ordered=feedback.ranked_arrival_repairs(components,parent,[*proposals,third],attempts=attempts,proposal_ranker=ranker)
        self.assertIs(next(ordered),third)
        attempts['parent']={'b':1}
        rest=list(ordered)
        self.assertEqual({id(p)for p in rest},{id(p)for p in proposals})
        self.assertEqual(len(ranker.calls),3)
        original=[*proposals,third]
        self.assertEqual(list(feedback.ranked_arrival_repairs(components,parent,original,attempts={},proposal_ranker=None)),original)

    def test_deployed_temporal_model_scores_the_actual_arrival_histories(self):
        components,profile,parent,_,compose,proposals=station_fixture()
        ranker=policy.TemporalProposalRanker(B/'neural_temporal/temporal_ranker.npz',profile,lambda *args:None)
        def describe(robot,state):
            q=np.asarray(state['q7']);xyz=np.asarray([[q[0],q[1],0.],[q[0],q[1],.1]])
            return dict(q=q,bounds=np.tile([-30.,30.],(2,1)),axis_points_m=xyz,
                axis_directions=np.asarray([[1.,0.,0.],[0.,1.,0.]]),prismatic=np.ones(2),
                process_point_m=xyz[-1]+[0,0,.05],outlet_m=xyz[-1],spray_axis=np.array([0.,0.,1.]),virtual_extension_m=.05)
        ranker.describe=describe;ranker._normalizer=lambda a,b:dict(origin_world_m=[0,0,0],length_scale_m=30.)
        with patch.object(policy,'compose_execution',side_effect=compose):
            ordered=list(feedback.ranked_arrival_repairs(components,parent,proposals,attempts={},proposal_ranker=ranker))
        self.assertEqual({id(p)for p in ordered},{id(p)for p in proposals})
        self.assertEqual(ranker.summary()['ranked_proposals'],2)
        self.assertGreater(ranker.summary()['commanded_pair_windows'],0)
        risks=[p['repair_source']['temporal_neural_ranking']['collision_risk_score']for p in ordered]
        self.assertEqual(risks,sorted(risks))
        self.assertTrue(all(not p['repair_source']['temporal_neural_ranking']['physical_acceptance_claimed']for p in ordered))


if __name__=='__main__':unittest.main()
