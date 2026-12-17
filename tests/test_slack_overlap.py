from copy import deepcopy
import unittest
from glueplan import propose_slack_overlap_seeds


def fixture(count=4):
    events=[];seq=0
    for index in range(count):
        r='robot_'+str(index)
        for code,t in [('DISPENSE_START',1 if index==0 else 11),
                       ('DISPENSE_END',5 if index==0 else 15),('EXECUTION_END',6 if index==0 else 20)]:
            seq+=1;events.append(dict(robot_id=r,time_s=t,sequence=seq,event_code=code,seam_id='task'+r,
                owner_id='mode_'+r,tool_symbol='port45'))
    return dict(native_request=dict(shared_profile=dict(robots={'robot_'+str(i):{}for i in range(count)})),
                common_clock=dict(original_events=events,Cmax_s=20,clock_sha256='example'),
                start_delays_s={'robot_'+str(i):0. for i in range(count)},air_node_waits_s={},accepted=True)


class SlackOverlapTests(unittest.TestCase):
    def test_post_processing_hold_is_reused_without_increasing_completion(self):
        ex=fixture();before=deepcopy(ex)
        # With no completion slack, the old initial-delay-only proposal has
        # no solution. This actual terminal air hold supplies movable credit.
        for e in ex['common_clock']['original_events']:
            if e['robot_id']=='robot_0'and e['event_code']=='EXECUTION_END':e['time_s']=20.
        ex['air_node_waits_s']={'robot_0':{'exit:robot_0':{'3':14.}}}
        ex['common_clock']['original_events'].append(dict(robot_id='robot_0',event_code='WAIT_START',
            time_s=6.,sequence=100,glue_on=False,air_owner_id='exit:robot_0',air_source_node_index=3))
        snapshot=deepcopy(ex);seeds=propose_slack_overlap_seeds(ex)
        self.assertTrue(seeds);seed=seeds[0]
        self.assertEqual(seed['predicted_all_robot_processing_s'],4.)
        self.assertEqual(seed['predicted_Cmax_s'],20.)
        self.assertEqual(seed['start_delays_s']['robot_0'],10.)
        self.assertEqual(seed['air_node_waits_s']['robot_0']['exit:robot_0']['3'],4.)
        self.assertEqual(seed['wait_credit_redistribution'][0]['withdrawn_s'],10.)
        self.assertTrue(seed['exact_release_times']);self.assertFalse(seed['joint_verified'])
        self.assertEqual(ex,snapshot)

    def test_work_region_is_not_an_equal_release_constraint(self):
        ex=fixture(3)
        for event in ex['common_clock']['original_events']:
            if event['robot_id']=='robot_1':
                event['time_s']={'DISPENSE_START':3.,'DISPENSE_END':7.,'EXECUTION_END':8.}[event['event_code']]
        defs=ex['native_request']['shared_profile']['robots']
        defs['robot_0']['rail_region']=defs['robot_1']['rail_region']='front'
        seed=propose_slack_overlap_seeds(ex)[0]
        self.assertEqual(seed['predicted_all_robot_processing_s'],4.)
        self.assertNotEqual(seed['start_delays_s']['robot_0'],seed['start_delays_s']['robot_1'])

    def test_uses_slack_without_extending_makespan_or_mutating_routes(self):
        ex=fixture();before=deepcopy(ex);seeds=propose_slack_overlap_seeds(ex)
        self.assertTrue(seeds)
        self.assertEqual(seeds[0]['added_start_delay_s'],10.)
        self.assertEqual(seeds[0]['predicted_all_robot_processing_s'],4.)
        self.assertLessEqual(seeds[0]['predicted_Cmax_s'],20.)
        self.assertFalse(seeds[0]['accepted']);self.assertFalse(seeds[0]['joint_verified'])
        self.assertEqual(ex,before)
        self.assertEqual(seeds[0]['type'],'numeric_processing_overlap')
        self.assertEqual(set(seeds[0]['selected_tasks']),set(ex['start_delays_s']))
        self.assertFalse(seeds[0]['local_processing_geometry_verified'])

    def test_robot_count_is_input_driven(self):
        for count in (2,3,5):
            seed=propose_slack_overlap_seeds(fixture(count))[0]
            self.assertEqual(seed['robot_count'],count)
            self.assertEqual(set(seed['start_delays_s']),set(fixture(count)['start_delays_s']))

    def test_selected_processing_targets_retain_mode_tool_and_local_time(self):
        ex=fixture()
        ex['start_delays_s']={r:2. for r in ex['start_delays_s']}
        for event in ex['common_clock']['original_events']:
            event['time_s']+=2.
        ex['common_clock']['Cmax_s']+=2.
        for seed in propose_slack_overlap_seeds(ex):
            for robot,target in seed['selected_tasks'].items():
                self.assertEqual(target['mode_id'],'mode_'+robot)
                self.assertEqual(target['tool_symbol'],'port45')
                self.assertEqual(target['duration_s'],4.)
                self.assertEqual(target['process_start_s'],1. if robot=='robot_0'else 11.)
            self.assertEqual(seed['target_source'],'actual_selected_motion_events')
            self.assertFalse(seed['local_processing_geometry_verified'])

    def test_multiple_early_chains_can_shift_when_no_existing_triple_window(self):
        ex=fixture()
        for e in ex['common_clock']['original_events']:
            if e['robot_id']=='robot_1':
                if e['event_code']=='DISPENSE_START':e['time_s']=6
                elif e['event_code']=='DISPENSE_END':e['time_s']=10
                else:e['time_s']=11
        seeds=propose_slack_overlap_seeds(ex)
        self.assertTrue(any(len([s for s in v.get('added_delays_s',{}).values()if s>0])>=2 for v in seeds))
        self.assertTrue(all(v['predicted_Cmax_s']<=20 for v in seeds))

    def test_missing_end_or_no_slack_is_not_success(self):
        ex=fixture();ex['common_clock']['original_events']=[e for e in ex['common_clock']['original_events']
            if not(e['robot_id']=='robot_0'and e['event_code']=='DISPENSE_END')]
        with self.assertRaises(ValueError):propose_slack_overlap_seeds(ex)
        ex=fixture()
        for e in ex['common_clock']['original_events']:
            if e['event_code']=='EXECUTION_END':e['time_s']=20
        self.assertEqual(propose_slack_overlap_seeds(ex),[])

    def test_region_pair_uses_equal_extra_delay(self):
        ex=fixture()
        for e in ex['common_clock']['original_events']:
            if e['robot_id']=='robot_1':
                e['time_s']={'DISPENSE_START':1,'DISPENSE_END':5,'EXECUTION_END':6}[e['event_code']]
        definitions=ex['native_request']['shared_profile']['robots']
        definitions['robot_0']['rail_region']='regionA'
        definitions['robot_1']['rail_region']='regionA'
        seeds=propose_slack_overlap_seeds(ex)
        self.assertTrue(seeds)
        for seed in seeds:
            self.assertEqual(seed['start_delays_s']['robot_0'],seed['start_delays_s']['robot_1'])
