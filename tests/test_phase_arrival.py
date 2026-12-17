from copy import deepcopy
import unittest
from glueplan._engine.workspace.abb_planner_release.backend.sdk_phase_arrival import (
    processing_arrival_offsets,propose_processing_arrival_repairs,check_phase_arrivals)


def fixture(count):
    robots=['arm'+str(i)for i in range(count)];events=[]
    for robot in robots:
        events.extend([dict(robot_id=robot,seam_id='target'+robot,event_code='DISPENSE_START',time_s=30.),
                       dict(robot_id=robot,seam_id='target'+robot,event_code='DISPENSE_END',time_s=32.),
                       dict(robot_id=robot,event_code='EXECUTION_END',time_s=100.)])
    events.extend([dict(robot_id=robots[0],seam_id='blocked',event_code='DISPENSE_START',time_s=5.),
                   dict(robot_id=robots[0],seam_id='blocked',event_code='DISPENSE_END',time_s=6.)])
    events.append(dict(robot_id=robots[0],seam_id='blocked',event_code='PATH_SAMPLE',time_s=4.,
        glue_on=False,air_owner_id='affected_entry',air_source_node_index=0))
    for robot in robots[1:]:
        for at,index in((9.,0),(24.,0),(29.,1)):
            events.append(dict(robot_id=robot,event_code='PATH_SAMPLE',time_s=at,glue_on=False,
                air_owner_id='entry'+str(at),air_source_node_index=index))
    execution=dict(start_delays_s={r:2. for r in robots},air_node_waits_s={},
                   common_clock=dict(original_events=events,Cmax_s=100.,clock_sha256='input'))
    targets={r:dict(task_id='target'+r,mode_id='mode'+r,tool_symbol='outlet')for r in robots}
    return execution,targets


class PhaseArrivalTests(unittest.TestCase):
    def test_equal_bound_slot_remains_available_for_parallelism_improvement(self):
        ex,targets=fixture(3)
        seeds=propose_processing_arrival_repairs(ex,targets,robot_id='arm0',task_id='blocked',
            reserved_robot_id='arm1',arrival_observations=[dict(delay_s=5.,status='arrival_samples_clear')],
            makespan_bound_s=105.)
        self.assertTrue(seeds)
        self.assertTrue(all(seed['predicted_Cmax_s']==105. for seed in seeds))
        self.assertEqual(propose_processing_arrival_repairs(ex,targets,robot_id='arm0',task_id='blocked',
            reserved_robot_id='arm1',arrival_observations=[dict(delay_s=5.,status='arrival_samples_clear')],
            makespan_bound_s=104.99),[])

    def test_motion_uses_own_local_time_and_peers_proposed_absolute_time(self):
        ex,_=fixture(2);events=ex['common_clock']['original_events'];records=[]
        def state(robot,time):return {'q':[time-5. if robot=='arm0'else 1. if time<8. else 10.]}
        def pair(a,sa,b,sb):
            distance=abs(sa['q'][0]-sb['q'][0])
            return dict(status='clear'if distance>.5 else'conflict',lower_bound_m=distance)
        observations=check_phase_arrivals(events,'arm0','blocked',[0.,3.],state_at=state,pair_check=pair,on_record=records.append)
        self.assertEqual([o['status']for o in observations],['process_conflict','arrival_samples_clear'])
        self.assertTrue(all(r['state_a']['q'][0]<=1. for r in records))
        self.assertEqual(observations[-1]['sample_step_s'],.025)
        self.assertFalse(observations[-1]['full_execution_verified'])

    def test_unresolved_distance_is_pending_instead_of_a_clear_slot(self):
        ex,_=fixture(2)
        observations=check_phase_arrivals(ex['common_clock']['original_events'],'arm0','blocked',[0.,3.],
            state_at=lambda r,t:{'q':[t]},pair_check=lambda *args:dict(status='unresolved',lower_bound_m=0.))
        self.assertEqual(len(observations),1)
        self.assertEqual(observations[0]['status'],'arrival_pending')

    def test_clear_processing_does_not_hide_a_conflicting_entry(self):
        ex,_=fixture(2)
        def state(robot,time):return {'q':[time-5. if robot=='arm0'else 10.], 'time':time}
        def pair(a,sa,b,sb):
            blocked=sa['q'][0]<0 and 7.4<=sb['time']<8.
            return dict(status='conflict'if blocked else'clear',lower_bound_m=0. if blocked else 1.)
        observation=check_phase_arrivals(ex['common_clock']['original_events'],'arm0','blocked',[3.],
            state_at=state,pair_check=pair)[0]
        self.assertEqual(observation['status'],'entry_motion_conflict')
        self.assertGreater(observation['phase_checked_pairs']['process'],0)
        self.assertFalse(observation['full_execution_verified'])

    def test_waiting_for_a_clear_arrival_still_requires_a_clear_hold(self):
        ex,_=fixture(2)
        def state(robot,time):return {'q':[time-5. if robot=='arm0'else 10.], 'time':time}
        def pair(a,sa,b,sb):
            blocked=sa['q'][0]<0 and 6.<=sb['time']<6.5
            return dict(status='conflict'if blocked else'clear',lower_bound_m=0. if blocked else 1.)
        observation=check_phase_arrivals(ex['common_clock']['original_events'],'arm0','blocked',[3.],
            state_at=state,pair_check=pair)[0]
        self.assertEqual(observation['status'],'entry_hold_conflict')

    def test_processing_boundaries_supply_offsets_for_other_robots_only(self):
        ex,_=fixture(3);events=ex['common_clock']['original_events']
        events.append(dict(robot_id='arm1',event_code='AIR_MOVE_END',time_s=10.))
        offsets=processing_arrival_offsets(events,'arm0','blocked',12.)
        self.assertIn(4.025,offsets);self.assertIn(5.025,offsets)
        self.assertEqual(offsets[0],0.);self.assertEqual(offsets[-1],12.)

    def test_usable_arrival_preserves_peer_prefix_and_translates_later_group(self):
        for count in(2,3,5):
            ex,targets=fixture(count);before=deepcopy(ex)
            seeds=propose_processing_arrival_repairs(ex,targets,robot_id='arm0',task_id='blocked',
                reserved_robot_id='arm1',arrival_observations=[dict(delay_s=5.,status='arrival_samples_clear')],
                makespan_bound_s=110.)
            self.assertTrue(seeds)
            for seed in seeds:
                self.assertEqual(seed['start_delays_s']['arm1'],2.)
                self.assertEqual(seed['start_delays_s'],ex['start_delays_s'])
                for gate in seed['synchronization_gates']:
                    if gate['robot_id']!='arm0':self.assertGreaterEqual(gate['original_time_s'],11.)
                    self.assertEqual(seed['air_node_waits_s'][gate['robot_id']][gate['owner_id']][str(gate['node_index'])],5.)
                self.assertFalse(seed['accepted']);self.assertFalse(seed['joint_verified'])
                self.assertTrue(seed['requires_new_all_pair_check'])
            self.assertEqual(ex,before)

    def test_idle_robot_retains_its_clock_without_an_invented_processing_target(self):
        ex,targets=fixture(4);targets.pop('arm3')
        ex['common_clock']['original_events']=[e for e in ex['common_clock']['original_events']
            if e['robot_id']!='arm3'or not e['event_code'].startswith('DISPENSE_')]
        seeds=propose_processing_arrival_repairs(ex,targets,robot_id='arm0',task_id='blocked',
            reserved_robot_id='arm1',arrival_observations=[dict(delay_s=5.,status='arrival_samples_clear')],
            makespan_bound_s=110.)
        self.assertTrue(seeds)
        self.assertTrue(all('arm3'not in seed['air_node_waits_s']for seed in seeds))

    def test_extra_entry_time_can_be_split_across_actual_gun_off_nodes(self):
        ex,targets=fixture(3)
        ex['common_clock']['original_events'].append(dict(robot_id='arm0',seam_id='blocked',
            event_code='PATH_SAMPLE',time_s=4.5,glue_on=False,
            air_owner_id='affected_entry',air_source_node_index=1))
        seeds=propose_processing_arrival_repairs(ex,targets,robot_id='arm0',task_id='blocked',
            reserved_robot_id='arm1',arrival_observations=[dict(delay_s=5.,status='arrival_samples_clear',
                added_node_waits_s={0:2.,1:3.})],makespan_bound_s=110.)
        self.assertEqual(seeds[0]['air_node_waits_s']['arm0']['affected_entry'],{'0':2.,'1':3.})
        for waits in({3:5.},{0:4.},{0:-1.,1:6.}):
            with self.assertRaises(ValueError):
                propose_processing_arrival_repairs(ex,targets,robot_id='arm0',task_id='blocked',
                    reserved_robot_id='arm1',arrival_observations=[dict(delay_s=5.,status='arrival_samples_clear',
                        added_node_waits_s=waits)],makespan_bound_s=110.)

    def test_unchecked_or_too_late_processing_slot_does_not_generate_a_repair(self):
        ex,targets=fixture(4)
        for observation in(dict(delay_s=5.,status='pending'),dict(delay_s=20.,status='arrival_samples_clear')):
            self.assertEqual(propose_processing_arrival_repairs(ex,targets,robot_id='arm0',task_id='blocked',
                reserved_robot_id='arm1',arrival_observations=[observation],makespan_bound_s=110.),[])

    def test_conflict_after_the_processing_group_does_not_shift_completed_targets(self):
        ex,targets=fixture(4)
        for event in ex['common_clock']['original_events']:
            if event['event_code']=='DISPENSE_START'and event.get('seam_id','').startswith('target'):event['time_s']=1.
            if event['event_code']=='DISPENSE_END'and event.get('seam_id','').startswith('target'):event['time_s']=2.
        seeds=propose_processing_arrival_repairs(ex,targets,robot_id='arm0',task_id='blocked',
            reserved_robot_id='arm1',arrival_observations=[dict(delay_s=5.,status='arrival_samples_clear')],
            makespan_bound_s=110.)
        self.assertTrue(seeds)
        self.assertEqual(set(seeds[0]['air_node_waits_s']),{'arm0'})
        self.assertEqual(seeds[0]['common_target_shift_s'],0.)
        self.assertTrue(seeds[0]['group_preserved_in_prefix'])
