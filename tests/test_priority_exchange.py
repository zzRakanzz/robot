from copy import deepcopy
import unittest
from glueplan._engine.workspace.abb_planner_release.backend.sdk_slack_overlap import propose_priority_exchange_seeds


def fixture(count):
    robots={'arm_'+str(i):{'rail_region':'front'if i<2 else'other'}for i in range(count)}
    delays={r:0. if i==0 else 20. for i,r in enumerate(robots)}
    events=[];seq=0
    for i,r in enumerate(robots):
        intervals=[(1.,5.),(21.,23.)]if i==0 else[(21.,23.),(27.,31.)]if i==1 else[(27.,31.)]
        for k,(a,b)in enumerate(intervals):
            for code,t in(('DISPENSE_START',a),('DISPENSE_END',b)):
                seq+=1;events.append(dict(robot_id=r,time_s=t,sequence=seq,event_code=code,seam_id=r+str(k),
                    owner_id='mode_'+r+str(k),tool_symbol='outlet'))
        seq+=1;events.append(dict(robot_id=r,time_s=24. if i==0 else 35.,sequence=seq,event_code='EXECUTION_END'))
    return dict(native_request={'shared_profile':{'robots':robots}},start_delays_s=delays,
        air_node_waits_s={'arm_1':{'closed_gun_entry':{'4':2.}}},
        common_clock=dict(original_events=events,Cmax_s=35.,clock_sha256='fixture'),accepted=True,joint_verified=True)


class PriorityExchangeTests(unittest.TestCase):
    def test_registered_groups_and_variable_robot_count(self):
        for count in(2,3,5):
            execution=fixture(count);before=deepcopy(execution)
            seeds=propose_priority_exchange_seeds(execution,minimum_overlap_s=1.,maximum_seeds=4)
            self.assertTrue(seeds,count)
            for seed in seeds:
                self.assertEqual(set(seed['start_delays_s']),set(execution['start_delays_s']))
                self.assertEqual(seed['earlier_robot_id'],'arm_1')
                self.assertLess(seed['predicted_Cmax_s'],35.)
                self.assertGreaterEqual(seed['predicted_all_robot_processing_s'],1.)
                self.assertEqual(seed['air_node_waits_s'],execution['air_node_waits_s'])
                self.assertFalse(seed['accepted']);self.assertFalse(seed['joint_verified'])
                self.assertTrue(seed['requires_new_all_pair_check'])
                self.assertEqual(seed['type'],'numeric_processing_overlap')
                self.assertEqual(set(seed['selected_tasks']),set(execution['start_delays_s']))
                self.assertFalse(seed['local_processing_geometry_verified'])
                window=max(seed['processing_windows_s'],key=lambda w:w[1]-w[0])
                midpoint=sum(window)/2
                for robot,target in seed['selected_tasks'].items():
                    start=target['process_start_s']+seed['start_delays_s'][robot]
                    self.assertLessEqual(start,midpoint)
                    self.assertGreater(start+target['duration_s'],midpoint)
                    self.assertTrue(any(e.get('owner_id')==target['mode_id'] and
                        e.get('tool_symbol')==target['tool_symbol'] and
                        e.get('seam_id')==target['task_id'] for e in execution['common_clock']['original_events']))
            self.assertEqual(execution,before)

    def test_target_overlap_is_not_claimed_when_the_intervals_do_not_allow_it(self):
        self.assertEqual(propose_priority_exchange_seeds(fixture(4),minimum_overlap_s=100.),[])

    def test_no_priority_difference_does_not_fabricate_an_exchange(self):
        execution=fixture(2);execution['start_delays_s']={r:0. for r in execution['start_delays_s']}
        self.assertEqual(propose_priority_exchange_seeds(execution),[])
