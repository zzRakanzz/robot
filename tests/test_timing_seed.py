from copy import deepcopy
import unittest
from glueplan import project_timing_seed
from glueplan._engine.workspace.abb_planner_release.backend.sdk_timing_seed import merge_timing_hint_sets


def execution(owner="old"):
    return dict(native_request=dict(shared_profile=dict(robots={"arm": dict(initial_q7=[0]*7)})),
                common_clock=dict(clock_sha256="example", original_events=[dict(
                    robot_id="arm", owner_id=owner, event_code="PATH_SAMPLE", glue_on=False,
                    air_source_node_index=i, air_source_time_s=float(i), q7=[i]*7,
                    tool_symbol="port45") for i in range(3)]),
                start_delays_s={"arm": 2.}, air_node_waits_s={"arm": {owner: {"1": 3.}}},
                accepted=True, joint_verified=True)


class TimingSeedTests(unittest.TestCase):
    def test_new_and_retained_proposals_keep_own_waits_and_sources(self):
        new=dict(start_delay_hints_s=[{'a':2.}],start_air_node_wait_hints_s=[{'a':{'air':{'1':3.}}}],
                 start_delay_hint_sources=[{'type':'new_slack'}])
        saved=dict(start_delay_hints_s=[{'a':4.}],start_delay_hint_sources=[{'type':'retained_group'}])
        before=deepcopy([new,saved]);merged=merge_timing_hint_sets(new,saved)
        self.assertEqual(merged['start_delay_hint_sources'],[{'type':'new_slack'},{'type':'retained_group'}])
        self.assertEqual(merged['start_air_node_wait_hints_s'],[{'a':{'air':{'1':3.}}},{}])
        self.assertEqual([new,saved],before)

    def test_repeated_saved_proposal_does_not_accumulate_each_round(self):
        saved=dict(start_delay_hints_s=[{'a':4.}],start_delay_hint_sources=[{'type':'group'}])
        one=merge_timing_hint_sets(saved,saved)
        self.assertEqual(len(one['start_delay_hints_s']),1)
        self.assertEqual(merge_timing_hint_sets(one,saved),one)

    def test_unpaired_provenance_is_rejected(self):
        with self.assertRaises(ValueError):
            merge_timing_hint_sets({'start_delay_hints_s':[],'start_delay_hint_sources':[{'type':'orphan'}]})

    def test_renamed_task_maps_by_full_directed_motion_and_not_acceptance(self):
        old, target = execution(), execution("renamed")
        before = deepcopy(old)
        seed = project_timing_seed(old, target)
        self.assertEqual(seed["air_node_waits_s"], {"arm": {"renamed": {"1": 3.}}})
        self.assertEqual(seed["start_delays_s"], {"arm": 2.})
        self.assertFalse(seed["accepted"])
        self.assertFalse(seed["joint_verified"])
        self.assertEqual(old, before)

    def test_changed_path_tool_or_motion_time_drops_wait(self):
        for field, value in [("q7", [.1]*7), ("tool_symbol", "port75"),
                             ("air_source_time_s", 1.1)]:
            target = execution()
            target["common_clock"]["original_events"][1][field] = value
            seed = project_timing_seed(execution(), target)
            self.assertEqual(seed["air_node_waits_s"], {})
            self.assertEqual(len(seed["discarded_waits"]), 1)

    def test_duplicate_motion_is_ambiguous(self):
        target = execution()
        target["common_clock"]["original_events"] += [dict(e, owner_id="duplicate")
            for e in deepcopy(target["common_clock"]["original_events"])]
        self.assertEqual(project_timing_seed(execution(), target)["air_node_waits_s"], {})

    def test_changed_initial_profile_and_invalid_controls_rejected(self):
        target = execution()
        target["native_request"]["shared_profile"]["robots"]["arm"]["initial_q7"][0] = 1
        with self.assertRaises(ValueError):
            project_timing_seed(execution(), target)
        old = execution()
        old["start_delays_s"]["arm"] = float("nan")
        with self.assertRaises(ValueError):
            project_timing_seed(old, execution())

    def test_changed_air_path_can_propose_unique_old_wait_pose(self):
        target=execution()
        target['common_clock']['original_events'][0]['q7']=[-.5]*7
        target['common_clock']['original_events'][1]['air_source_time_s']=2.
        seed=project_timing_seed(execution(),target,match_wait_anchors=True)
        self.assertEqual(seed['air_node_waits_s'],{'arm':{'old':{'1':3.}}})
        self.assertEqual(seed['retained_waits'][0]['anchor_mapping'],
            'same_air_operation_unique_pose_and_tool')
        self.assertFalse(seed['joint_verified'])

    def test_changed_air_wait_pose_cannot_cross_tool_owner_or_ambiguous_nodes(self):
        for variant in ('tool','owner','duplicate'):
            target=execution()
            target['common_clock']['original_events'][0]['q7']=[-.5]*7
            nodes=target['common_clock']['original_events']
            if variant=='tool':nodes[1]['tool_symbol']='another'
            elif variant=='owner':
                for node in nodes:node['owner_id']='unrelated'
            else:nodes[2]['q7']=nodes[1]['q7'][:]
            seed=project_timing_seed(execution(),target,match_wait_anchors=True)
            self.assertEqual(seed['air_node_waits_s'],{})
