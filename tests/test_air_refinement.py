from copy import deepcopy
import unittest

from glueplan._engine.workspace.abb_planner_release.backend.sdk_air_shortcut import (
    propose_air_refinement, rewrite_air_plan)


def fixture(count):
    chains={};exits=[];events=[];master_chains={};master_exits=[];paths=[]
    for i in range(count):
        robot='arm_'+str(i);task='curve_'+str(i)
        path=dict(proposal_id='incoming_'+str(i),q7=[[0.,0.],[.8,0.],[.2,0.],[.9,0.],[.4,0.]],
                  time_s=[0.,1.,2.,3.,4.],tool_symbol='one_rigid_tool',glue_on=[False]*5)
        exit_path=dict(proposal_id='exit_'+str(i),q7=[[.4,0.],[0.,0.]],time_s=[0.,1.],tool_symbol='one_rigid_tool')
        op=dict(task_id=task,robot_id=robot,process=dict(q7=[[.4,0.],[.4,.1]],time_s=[0.,1.]),incoming_air_path=path)
        chains[robot]=[op];exits.append(dict(robot_id=robot,task_id=task,path=exit_path))
        events.append(dict(robot_id=robot,event_code='EXECUTION_END',time_s=10+i*5))
        master_chains[robot]=[dict(task_id=task,transfer=dict(path_id=path['proposal_id'],duration_s=4.))]
        master_exits.append(dict(robot_id=robot,path_id=exit_path['proposal_id'],duration_s=1.))
        paths.extend((path,exit_path))
    components=dict(robot_chains=chains,final_exits=exits)
    execution=dict(common_clock=dict(original_events=events),start_delays_s={r:0. for r in chains},air_node_waits_s={})
    return components,execution,dict(robot_chains=master_chains,pending_final_exits=master_exits),paths


class AirRefinementTests(unittest.TestCase):
    def test_fixed_rail_joint_detour_on_critical_arm_is_not_omitted(self):
        c,e,_,_=fixture(2)
        c['robot_chains']['arm_1'][0]['incoming_air_path'].update(
            q7=[[0.,0.],[0.,1.],[0.,.2]],time_s=[0.,4.,8.],glue_on=[False]*3)
        p=propose_air_refinement(c,e,duration_for=lambda *args:.1,
            verify_edge=lambda *args:dict(valid=True),maximum_paths=1)
        self.assertTrue(p['changed'])
        self.assertEqual(p['searches'][0]['robot_id'],'arm_1')
        self.assertEqual(p['changes'][0]['after']['rail_travel_m'],0.)
        self.assertLess(p['changes'][0]['after']['duration_s'],8.)
        self.assertFalse(p['joint_verified'])

    def test_multiple_blockers_do_not_starve_current_critical_arm(self):
        c,e,_,_=fixture(4)
        def trial(robot):
            return dict(Cmax_s=20.,pair_result=dict(status='conflict',witness=dict(
                robot_a=robot,robot_b='arm_3',time_s=2.,
                state_a=dict(owner_id='air:'+robot+':curve_'+robot[-1]),
                state_b=dict(owner_id='process'))))
        p=propose_air_refinement(c,e,duration_for=lambda *args:.1,
            verify_edge=lambda *args:dict(valid=True),maximum_paths=2,
            temporal_conflicts=[trial('arm_0'),trial('arm_1')])
        self.assertEqual([r['robot_id']for r in p['searches']],['arm_0','arm_3'])
        self.assertFalse(p['accepted'])

    def test_earlier_arm_exit_blocking_critical_peer_is_selected(self):
        c,e,_,_=fixture(3)
        # No rail reversal: this path was previously never considered, even
        # when it blocked the robot determining the station completion time.
        c['final_exits'][0]['path']=dict(proposal_id='blocked_exit',q7=[[.4,0.],[.2,.8],[0.,0.]],
            time_s=[0.,2.,4.],tool_symbol='one_rigid_tool')
        witness=dict(robot_a='arm_0',robot_b='arm_2',time_s=8.,
            state_a=dict(owner_id='exit:arm_0',phase='exit'),
            state_b=dict(owner_id='mode:arm_2',phase='process'))
        conflict=dict(Cmax_s=18.,clock_sha256='earlier_start_proposal',
            pair_result=dict(status='conflict',witness=witness))
        before=deepcopy(c)
        p=propose_air_refinement(c,e,duration_for=lambda *args:.1,verify_edge=lambda *args:dict(valid=True),
            maximum_paths=1,temporal_conflicts=[conflict])
        self.assertTrue(p['changed'])
        self.assertEqual(p['searches'][0]['operation_id'],'exit:arm_0')
        self.assertEqual(p['searches'][0]['temporal_blocker']['peer_robot_id'],'arm_2')
        self.assertEqual(c,before)
        self.assertEqual(p['components']['robot_chains'],c['robot_chains'])
        self.assertFalse(p['joint_verified'])

    def test_blocker_hint_does_not_accept_unknown_geometry_or_wrong_owner(self):
        c,e,_,_=fixture(2)
        conflict=dict(pair_result=dict(status='conflict',witness=dict(robot_a='arm_0',robot_b='arm_1',time_s=2.,
            state_a=dict(owner_id='air:arm_0:curve_0'),state_b=dict(owner_id='not_an_operation'))))
        p=propose_air_refinement(c,e,duration_for=lambda *args:.1,
            verify_edge=lambda *args:dict(valid=False,status='budget_pending'),maximum_paths=1,
            temporal_conflicts=[conflict])
        self.assertEqual(p['searches'][0]['robot_id'],'arm_0')
        self.assertFalse(p['changed']);self.assertFalse(p['accepted'])

    def test_single_peer_release_feedback_precedes_unrelated_global_shift(self):
        c,e,_,_=fixture(3)
        c['final_exits'][0]['path']=dict(proposal_id='blocked_exit',q7=[[.4,0.],[.2,.8],[0.,0.]],
            time_s=[0.,2.,4.],tool_symbol='one_rigid_tool')
        e['start_delays_s']['arm_2']=10.
        def trial(owner,cmax,delays):
            return dict(Cmax_s=cmax,start_delays_s=delays,pair_result=dict(status='conflict',witness=dict(
                robot_a='arm_0',robot_b='arm_2',time_s=8.,state_a=dict(owner_id=owner),state_b=dict(owner_id='process'))))
        global_shift=trial('air:arm_0:curve_0',10.,dict(arm_0=1.,arm_1=0.,arm_2=0.))
        peer_release=trial('exit:arm_0',19.,dict(arm_0=0.,arm_1=0.,arm_2=9.))
        p=propose_air_refinement(c,e,duration_for=lambda *args:.1,verify_edge=lambda *args:dict(valid=True),
            maximum_paths=1,temporal_conflicts=[global_shift,peer_release])
        self.assertEqual(p['searches'][0]['operation_id'],'exit:arm_0')
        self.assertTrue(p['searches'][0]['temporal_blocker']['unchanged_motion_blocks_peer_release'])

    def test_actual_completion_prioritizes_bottleneck_with_variable_roster(self):
        for count in (2,3,5):
            components,execution,_,_=fixture(count);before=deepcopy(components)
            called=[]
            def checker(robot,*args):called.append(robot);return dict(valid=True,source='analytic_empty_cell')
            proposal=propose_air_refinement(components,execution,duration_for=lambda *args:.1,
                verify_edge=checker,maximum_paths=1)
            self.assertTrue(proposal['changed'])
            self.assertEqual(set(called),{'arm_'+str(count-1)})
            self.assertEqual(components,before)
            self.assertFalse(proposal['accepted']);self.assertFalse(proposal['joint_verified'])

    def test_holds_remain_at_same_pose_and_processing_sequence_is_unchanged(self):
        c,e,_,_=fixture(2);e['air_node_waits_s']={'arm_1':{'air:arm_1:curve_1':{'2':7.5}}}
        before=deepcopy(c)
        p=propose_air_refinement(c,e,duration_for=lambda *args:.1,verify_edge=lambda *args:dict(valid=True))
        new=p['components']['robot_chains']['arm_1'][0]['incoming_air_path']
        hold=p['air_node_waits_s']['arm_1']['air:arm_1:curve_1'];index=int(next(iter(hold)))
        self.assertEqual(new['q7'][index],before['robot_chains']['arm_1'][0]['incoming_air_path']['q7'][2])
        self.assertEqual(hold[str(index)],7.5)
        for robot in c['robot_chains']:
            self.assertEqual(p['components']['robot_chains'][robot][0]['process'],before['robot_chains'][robot][0]['process'])

    def test_rejected_and_unknown_chords_do_not_replace_original_motion(self):
        for status in ('actual_collision_or_clearance','budget_pending'):
            c,e,_,_=fixture(2)
            p=propose_air_refinement(c,e,duration_for=lambda *args:.1,
                verify_edge=lambda *args:dict(valid=False,status=status))
            self.assertFalse(p['changed']);self.assertEqual(p['changes'],[])
            self.assertEqual(p['components']['robot_chains'],c['robot_chains'])

    def test_committed_plan_recomposes_exact_new_paths_with_same_tasks(self):
        c,e,m,paths=fixture(3);old=deepcopy(m)
        p=propose_air_refinement(c,e,duration_for=lambda *args:.1,verify_edge=lambda *args:dict(valid=True),maximum_paths=2)
        new_master,new_paths=rewrite_air_plan(m,paths,p['changes']);by_id={x['proposal_id']:x for x in new_paths}
        for change in p['changes']:
            row=next(op for op in new_master['robot_chains'][change['robot_id']]if op['task_id']==change['task_id'])
            self.assertEqual(by_id[row['transfer']['path_id']],change['path'])
            self.assertEqual(row['transfer']['duration_s'],change['after']['duration_s'])
        self.assertEqual(m,old)
        self.assertEqual({r:[op['task_id']for op in chain]for r,chain in m['robot_chains'].items()},
                         {r:[op['task_id']for op in chain]for r,chain in new_master['robot_chains'].items()})
