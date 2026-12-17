from copy import deepcopy
import unittest
from glueplan._engine.workspace.abb_planner_release.backend.sdk_candidate_expansion import select_execution_expansions


def fixture(count=4):
    names=['arm_'+str(i)for i in range(count)]
    robots={r:dict(world_from_base_zero_m=[[1,0,0,0],[0,1,0,i],[0,0,1,0],[0,0,0,1]],
        fixed_rail_interval_m=[-1,1],e1_world_displacement_per_m=[1,0,0])for i,r in enumerate(names)}
    chains={r:[]for r in names};critical=names[-1]
    chains[critical]=[dict(task_id='curve',process=dict(time_s=[0.,4.]),incoming_air_path=dict(time_s=[0.,12.]))]
    ex=dict(common_clock=dict(original_events=[dict(robot_id=r,event_code='EXECUTION_END',time_s=100. if r==critical else 30.+i)
        for i,r in enumerate(names)]))
    return dict(robot_chains=chains),ex,robots,{'curve':[[.2,1.,.5],[.5,1.,.5]]},{'curve':names},[dict(task_id='curve',robot_id=critical)]


class CandidateExpansionTests(unittest.TestCase):
    def test_equal_global_gain_prefers_near_rail_over_unrealized_transfer_savings(self):
        args=list(fixture());components,execution,_,points,eligible,modes=args
        components['robot_chains']['arm_3'].append(dict(task_id='far_curve',
            process=dict(time_s=[0.,4.]),incoming_air_path=dict(time_s=[0.,24.])))
        for event in execution['common_clock']['original_events']:
            if event['robot_id']=='arm_2':event['time_s']=90.
        points['far_curve']=[[0.,20.,.5]]
        eligible.update(curve=['arm_1','arm_3'],far_curve=['arm_1','arm_3'])
        modes.append(dict(task_id='far_curve',robot_id='arm_3'))
        rows=select_execution_expansions(*args,maximum_tasks=2)
        self.assertEqual([r['task_id']for r in rows],['curve','far_curve'])
        self.assertEqual(rows[0]['optimistic_cycle_relief_s'],rows[1]['optimistic_cycle_relief_s'])
        self.assertLess(rows[0]['optimistic_pair_completion_relief_s'],rows[1]['optimistic_pair_completion_relief_s'])
        self.assertLess(rows[0]['max_point_to_rail_m'],rows[1]['max_point_to_rail_m'])

    def test_another_global_bottleneck_does_not_suppress_balancing_a_busy_chain(self):
        args=list(fixture());components,execution,_,_,eligible,modes=args
        components['robot_chains']['arm_2']=components['robot_chains']['arm_3']
        components['robot_chains']['arm_3']=[dict(task_id='other',process=dict(time_s=[0.,10.]),incoming_air_path=dict(time_s=[0.,1.]))]
        for event in execution['common_clock']['original_events']:
            if event['robot_id']=='arm_2':event['time_s']=90.
        args[3]['other']=[[0.,0.,0.]];eligible.update(curve=['arm_0','arm_2'],other=['arm_3'])
        modes[:]=[dict(task_id='curve',robot_id='arm_2'),dict(task_id='other',robot_id='arm_3')]
        rows=select_execution_expansions(*args)
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]['current_robot_id'],rows[0]['target_robot_id']),('arm_2','arm_0'))
        self.assertEqual(rows[0]['optimistic_cycle_relief_s'],0.)
        self.assertGreater(rows[0]['optimistic_pair_completion_relief_s'],0.)
        self.assertFalse(rows[0]['accepted']);self.assertFalse(rows[0]['estimated_execution_cost_available'])

    def test_uses_measured_bottleneck_and_arbitrary_roster(self):
        for count in (2,3,5):
            args=fixture(count);before=deepcopy(args)
            rows=select_execution_expansions(*args)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['current_robot_id'],'arm_'+str(count-1))
            self.assertGreater(rows[0]['optimistic_cycle_relief_s'],0)
            self.assertFalse(rows[0]['accepted']);self.assertFalse(rows[0]['estimated_execution_cost_available'])
            self.assertEqual(args,before)

    def test_only_current_ownership_choices_and_missing_modes_enter(self):
        args=list(fixture());args[4]={'curve':['arm_0','arm_3']}
        self.assertEqual(select_execution_expansions(*args)[0]['target_robot_id'],'arm_0')
        args[5].append(dict(task_id='curve',robot_id='arm_0'))
        self.assertEqual(select_execution_expansions(*args),[])

    def test_rail_geometry_and_service_history_change_priority(self):
        args=fixture()
        first=select_execution_expansions(*args)[0]
        self.assertEqual(first['target_robot_id'],'arm_1')
        second=select_execution_expansions(*args,attempts=[dict(task_id='curve',target_robot_id='arm_1')])[0]
        self.assertNotEqual(second['target_robot_id'],'arm_1')
        args[2]['arm_1']['fixed_rail_interval_m']=[20.,21.]
        self.assertNotEqual(select_execution_expansions(*args)[0]['target_robot_id'],'arm_1')

    def test_no_other_arm_or_completion_slack_produces_no_claim(self):
        self.assertEqual(select_execution_expansions(*fixture(1)),[])
        args=fixture()
        for event in args[1]['common_clock']['original_events']:event['time_s']=100.
        self.assertEqual(select_execution_expansions(*args),[])
