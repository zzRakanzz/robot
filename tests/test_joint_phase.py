from copy import deepcopy
import unittest
from glueplan import propose_joint_phase_seeds


def fixture(count=4):
    # Every chain processes locally at t=1..5 and ends at 10. Their inherited
    # initial waits differ, so reducing a single wait cannot align all arms.
    delays={f'arm_{i}':float(20*i)for i in range(count)}
    events=[]
    for robot,delay in delays.items():
        for code,t in(('DISPENSE_START',1.),('DISPENSE_END',5.),('EXECUTION_END',10.)):
            events.append(dict(robot_id=robot,event_code=code,time_s=t+delay,sequence=len(events)+1,
                seam_id='route_'+robot,owner_id='mode_'+robot,tool_symbol='port75'))
    return dict(native_request=dict(shared_profile=dict(robots={r:{}for r in delays})),
        common_clock=dict(original_events=events,Cmax_s=max(delays.values())+10.,clock_sha256='fixture'),
        start_delays_s=delays,air_node_waits_s={})


class JointPhaseTests(unittest.TestCase):
    def test_joint_release_removes_inherited_serial_start(self):
        execution=fixture();before=deepcopy(execution)
        seed=propose_joint_phase_seeds(execution,minimum_overlap_s=3.)[0]
        self.assertEqual(seed['predicted_Cmax_s'],10.)
        self.assertEqual(seed['predicted_all_robot_processing_s'],4.)
        self.assertTrue(all(t==0. for t in seed['start_delays_s'].values()))
        self.assertFalse(seed['accepted']);self.assertFalse(seed['joint_verified'])
        self.assertTrue(seed['requires_new_all_pair_check'])
        self.assertEqual(execution,before)

    def test_preserves_internal_waits_and_explicit_process_targets(self):
        execution=fixture();execution['air_node_waits_s']={'arm_2':{'air:arm_2:route_arm_2':{'4':2.}}}
        for seed in propose_joint_phase_seeds(execution):
            self.assertEqual(seed['air_node_waits_s'],execution['air_node_waits_s'])
            for robot,target in seed['selected_tasks'].items():
                self.assertEqual(target['mode_id'],'mode_'+robot)
                self.assertEqual(target['tool_symbol'],'port75')
                self.assertEqual(target['process_start_s'],1.)
                self.assertEqual(target['duration_s'],4.)

    def test_roster_is_input_driven_and_no_advance_means_no_proposal(self):
        for count in(2,3,5):
            self.assertEqual(propose_joint_phase_seeds(fixture(count))[0]['robot_count'],count)
        execution=fixture()
        for event in execution['common_clock']['original_events']:
            event['time_s']-=execution['start_delays_s'][event['robot_id']]
        execution['start_delays_s']={r:0. for r in execution['start_delays_s']}
        execution['common_clock']['Cmax_s']=10.
        self.assertEqual(propose_joint_phase_seeds(execution),[])

    def test_geometry_budget_retains_distinct_release_phases(self):
        seeds=propose_joint_phase_seeds(fixture(),maximum_seeds=3)
        self.assertGreaterEqual(len(seeds),2)
        self.assertGreater(len({seed['start_delays_s']['arm_3']for seed in seeds}),1)

    def test_incomplete_events_and_invalid_budget_rejected(self):
        execution=fixture();execution['common_clock']['original_events'].pop()
        with self.assertRaises(ValueError):propose_joint_phase_seeds(execution)
        for options in(dict(quantum_s=0.),dict(beam_width=0),dict(minimum_overlap_s=float('nan'))):
            with self.assertRaises(ValueError):propose_joint_phase_seeds(fixture(),**options)
