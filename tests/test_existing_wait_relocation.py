"""Retain an improved process clock while repairing a conflicting held pose."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys, unittest
import glueplan

sys.path.insert(0,str(Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'))
from compose_current_execution import compose_execution
from shared_route_common_time import _state
from reservation_progress_feedback import proposed_repairs
sys.path.pop(0)


def fixture(count):
    robots=['arm'+str(i)for i in range(count)]
    q=lambda x:[x,0.,0.]
    components=dict(run_id='test',assignment_id='test',profile_id='test',robot_chains={},final_exits=[])
    for i,r in enumerate(robots):
        entry=[q(0.),q(.1),q(.2)]if i==0 else[q(1.),q(-.2),q(-.4)]
        process=[entry[-1],q(.3 if i==0 else-.5)]
        components['robot_chains'][r]=[dict(task_id='t'+r,mode_id='m'+r,tool_symbol='port',
            incoming_air_path=dict(q7=entry,time_s=[0.,2.,4.],tool_symbol='port'),
            process=dict(q7=process,time_s=[0.,.5]))]
        components['final_exits'].append(dict(robot_id=r,task_id='t'+r,
            path=dict(q7=[process[-1],entry[0]],time_s=[0.,4.],tool_symbol='port')))
    profile=SimpleNamespace(profile_id='test',initial_q7=lambda r:q(0. if r==robots[0]else 1.),
        to_dict=lambda:dict(robots={r:dict(source_initial_tool_symbol='port')for r in robots}))
    waits={r:{'air:'+r+':t'+r:{'1'if i==0 else'0':1.}}for i,r in enumerate(robots)}
    trial=dict(start_delays_s={r:0. for r in robots},air_node_waits_s=waits,clock_sha256='parent')
    raw=compose_execution(components,[],profile,**{k:trial[k]for k in('start_delays_s','air_node_waits_s')},events_only=True)
    trial['Cmax_s']=raw['Cmax_s']
    a,b=robots[:2]
    trial['pair_result']=dict(status='conflict',witness=dict(time_s=2.5,robot_a=a,robot_b=b,
        state_a=_state(raw['command_chains'][a]['original_clock_nodes'],2.5),
        state_b=_state(raw['command_chains'][b]['original_clock_nodes'],2.5)))
    target={r:dict(task_id='t'+r,seed_process_start_s=5.)for r in robots}
    return components,profile,trial,target,raw


class ExistingWaitRelocationTests(unittest.TestCase):
    def test_wait_view_keeps_every_arm_pose_and_exact_wait_boundaries(self):
        components,profile,parent,_,raw=fixture(4)
        view=compose_execution(components,[],profile,start_delays_s=parent['start_delays_s'],
            air_node_waits_s=parent['air_node_waits_s'],wait_events_only=True)
        self.assertEqual(raw['command_chains'],view['command_chains'])
        self.assertEqual(view['original_events'],[e for e in raw['original_events']
            if e['event_code'] in ('WAIT_START','WAIT_END')])
        self.assertFalse(view['joint_verified'])

    def test_network_queries_actual_shifted_motion_against_every_peer(self):
        from test_temporal_reservation import TemporalTests,B
        from unittest.mock import patch
        with patch.object(sys,'path',[str(B),*sys.path]):
            from temporal_reservation_policy import TemporalProposalRanker
        for count in (2,4,5):
            components,profile,parent,target,raw=fixture(count)
            profile.robot_ids=tuple(target)
            proposal=next(p for p in proposed_repairs(components,profile,parent,target,
                cmax_upper_s=raw['Cmax_s'],only_yielding_robot='arm0')
                if p['repair_source'].get('variant')=='relocate_existing_hold')
            ranker=TemporalProposalRanker(B/'neural_temporal/temporal_ranker.npz',profile,None)
            ranker.describe=TemporalTests().fixture()[1]
            ranker._normalizer=lambda *pair:dict(origin_world_m=[0.,0.,0.],length_scale_m=2.)
            score=ranker(components,parent,proposal)
            motion=score['relocated_motion']
            self.assertEqual((motion['release_s'],motion['rejoin_s']),(1.,3.))
            checks=score['forecast_pair_checks']
            for t in motion['forecast_times_s']:
                self.assertEqual({c['robot_b'] for c in checks if c['time_s']==t and c['robot_a']=='arm0'},
                    set(target)-{'arm0'})
            self.assertFalse(score['physical_acceptance_claimed'])
            self.assertEqual(score,ranker(components,parent,proposal))
            self.assertEqual(ranker.cached_proposals,1)
            from reservation_progress_feedback import reject_hold_conflicts
            records=[]
            def oracle(a,sa,b,sb):
                return dict(status='conflict' if 0.<sa['q7'][0]<.1 else 'clear')
            result=reject_hold_conflicts(components,profile,proposal,oracle,records.append)
            self.assertEqual(result['status'],'relocated_motion_conflict')
            self.assertTrue(result['screening_only'])
            self.assertFalse(result['all_pairs_checked'])
            self.assertLess(result['witness']['time_s'],3.)

    def test_hold_can_move_before_an_earlier_task_without_moving_later_target(self):
        components,profile,trial,target,raw=fixture(3)
        for r,chain in components['robot_chains'].items():
            first=deepcopy(chain[0]);first.update(task_id='prefix'+r,mode_id='prefix_mode'+r)
            first['process']=dict(q7=[first['incoming_air_path']['q7'][-1],first['incoming_air_path']['q7'][0]],time_s=[0.,.5])
            chain.insert(0,first)
            target[r]['seed_process_start_s']=9.5
        raw=compose_execution(components,[],profile,start_delays_s=trial['start_delays_s'],
            air_node_waits_s=trial['air_node_waits_s'],events_only=True)
        trial['pair_result']['witness']['time_s']=7.
        for side,r in(('a','arm0'),('b','arm1')):
            trial['pair_result']['witness']['state_'+side]=_state(raw['command_chains'][r]['original_clock_nodes'],7.)
        proposals=list(proposed_repairs(components,profile,trial,target,cmax_upper_s=raw['Cmax_s'],only_yielding_robot='arm0'))
        p=next(p for p in proposals if p['repair_source'].get('variant')=='relocate_existing_hold'
            and p['repair_source']['wait_owner']=='air:arm0:prefixarm0')
        actual=compose_execution(components,[],profile,start_delays_s=p['start_delays_s'],
            air_node_waits_s=p['air_node_waits_s'],events_only=True)
        start=lambda ex,task:next(e['time_s']for e in ex['original_events']if e['robot_id']=='arm0'
            and e['event_code']=='DISPENSE_START'and e['seam_id']==task)
        self.assertAlmostEqual(start(actual,'prefixarm0'),start(raw,'prefixarm0')+1.)
        self.assertAlmostEqual(start(actual,'tarm0'),start(raw,'tarm0'))
        self.assertAlmostEqual(actual['Cmax_s'],raw['Cmax_s'])
        self.assertTrue(p['repair_source']['full_roster_pairs_required'])

    def test_existing_hold_moves_without_extending_cycle_or_delaying_processing(self):
        for count in(2,3,5):
            components,profile,trial,target,raw=fixture(count);before=deepcopy(trial)
            proposals=list(proposed_repairs(components,profile,trial,target,cmax_upper_s=raw['Cmax_s'],
                only_yielding_robot='arm0'))
            moves=[p for p in proposals if p['repair_source'].get('variant')=='relocate_existing_hold']
            self.assertTrue(moves)
            p=moves[0]
            actual=compose_execution(components,[],profile,start_delays_s=p['start_delays_s'],
                air_node_waits_s=p['air_node_waits_s'],events_only=True)
            self.assertAlmostEqual(actual['Cmax_s'],9.5)
            self.assertEqual(p['repair_source']['extra_wait_s'],0.)
            self.assertAlmostEqual(p['repair_source']['numeric_processing_overlap_s'],.5)
            self.assertTrue(p['repair_source']['full_roster_pairs_required'])
            for r in target:
                for code in('DISPENSE_START','DISPENSE_END','EXECUTION_END'):
                    when=lambda ex:next(e['time_s']for e in ex['original_events']if e['robot_id']==r and e['event_code']==code)
                    self.assertAlmostEqual(when(raw),when(actual))
                old_nodes=raw['command_chains'][r]['original_clock_nodes']
                new_nodes=actual['command_chains'][r]['original_clock_nodes']
                for at in(3.,3.5,4.8,5.25,7.,9.5):
                    self.assertEqual(_state(old_nodes,at)['q7'],_state(new_nodes,at)['q7'])
            # The actual former witness has changed; it is not inherited as clear.
            old_a=trial['pair_result']['witness']['state_a']['q7'][0]
            new_a=_state(actual['command_chains']['arm0']['original_clock_nodes'],2.5)['q7'][0]
            self.assertNotEqual(old_a,new_a)
            self.assertEqual(trial,before)

    def test_slower_or_zero_overlap_relocations_are_not_proposed(self):
        components,profile,trial,target,raw=fixture(3)
        self.assertEqual(list(proposed_repairs(components,profile,trial,target,
            cmax_upper_s=raw['Cmax_s']-.1,only_yielding_robot='arm0')),[])
        for r,op in components['robot_chains'].items():
            if r=='arm2':op[0]['process']['time_s']=[0.,0.]
        self.assertFalse(any(p['repair_source'].get('variant')=='relocate_existing_hold'
            for p in proposed_repairs(components,profile,trial,target,cmax_upper_s=raw['Cmax_s'],only_yielding_robot='arm0')))


if __name__=='__main__':unittest.main()
