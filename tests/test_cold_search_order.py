"""Budgeted search from the process end, independent of station identifiers."""
from pathlib import Path
import sys
import unittest
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch

import glueplan
import numpy as np
from types import SimpleNamespace

B = Path(glueplan.__file__).parent / "_engine/workspace/abb_planner_release/backend"
with patch.object(sys, "path", [str(B), *sys.path]):
    from generate_remaining_process_modes import contact_resume_basis
    from generate_remaining_process_modes import entry_has_follow_source,point_workflow_key
    from generate_remaining_process_modes import remember_entry_feedback
    from generate_remaining_process_modes import entry_ik_key,closed_entry_ik,parked_turn_key
    from generate_remaining_process_modes import cold_search_order, lend_unused_queries, order_parked_targets
    from generate_remaining_process_modes import reserve_nearby_follow,interrupted_follow_span
    from curve_mode_planner import transverse_entry_seeds
    from curve_mode_planner import target_facing_seed,relieved_follow,terminal_follow
    from paper_cooperative_runtime import outlet_retry_pool,fresh_curve_turn
    from paper_cold_modes import follow_frontier
    from paper_cooperative_runtime import next_repair_task, advancing_pivot, advance_interrupted_follow, deferred_openings, exhausted_prefixes


class EntryMissTests(unittest.TestCase):
    def test_completed_entry_needs_local_point_seed_or_rebind_pointer(self):
        q=[.1]*7
        work=dict(hard_predecessor_method='valid_prefix_hard_step/v1',complete=True,
                  q7=[q],profile_id='p',physical_scene='scene',reference_revision='r',policy='v1')
        attempt=dict(entry_continuation=work,robot_id='arm',tool_symbol='port',
                     seed_q7=[0.]*7,rail_controls_m=[0.]*4,axial_roll_rad=0.,
                     world_tilt_rotvec_rad=[0.]*3,entry_direction_field='test',
                     entry_world_rotation_offset_rad=[0.]*3,continuous_branch_rank=0,entry_source_u=1.)
        self.assertFalse(entry_has_follow_source(attempt))
        self.assertTrue(entry_has_follow_source(dict(attempt,entry_continuation=dict(work,complete=False))))
        self.assertFalse(entry_has_follow_source(dict(attempt,entry_continuation_source={'diagnostic_only':True})))
        pointer=dict(output='source',process_modes_sha256='h',attempt_index=0,history_order=[1,'source',0])
        self.assertTrue(entry_has_follow_source(dict(attempt,entry_continuation_source=pointer)))
        attempt.update(point_follow_from_hard_entry=True,point_follow_seed_q7=q,
                       point_follow_orientation_profile='along')
        self.assertIsNotNone(point_workflow_key(attempt))
        self.assertTrue(entry_has_follow_source(attempt))
        self.assertFalse(entry_has_follow_source(dict(attempt,point_follow_seed_q7=[0.]*7)))

    def test_paused_contact_uses_only_bound_rejected_state(self):
        context=dict(source_u=.4,physical_scene='scene-a')
        work=dict(retained_q7=[0.]*7,context=context)
        state=dict(policy='unfinished_fixed_point_contact_repair/v1',context=context,
                   observation_id=0,whole_state_accepted=False,validity_inherited=False,
                   contact_revision_work=work,q7=[0.]*7,physical_scene='scene-a')
        pause=dict(reason='search_budget_pending',source_u=.4,point_search_state=state)
        self.assertIs(contact_resume_basis(pause,work),state)
        obs=dict(q7=[1.]*7)
        self.assertIs(contact_resume_basis(dict(pause,observation=obs),work),obs)
        for change in [dict(q7=[1.]*7),dict(physical_scene='scene-b'),dict(observation_id=None),
                       dict(validity_inherited=True),dict(whole_state_accepted=True),dict(context={})]:
            with self.assertRaises(ValueError):
                contact_resume_basis(dict(pause,point_search_state=dict(state,**change)),work)
        with self.assertRaises(ValueError):
            contact_resume_basis(dict(pause,source_u=.3),work)

    def test_initial_reach_uses_rail_endpoints_and_actual_curve_depth(self):
        from generate_remaining_process_modes import reach_limited_start
        for sign in (-1.,1.):
            arm=SimpleNamespace(joint_count=6,rail_sign=sign,base_zero=np.eye(4),
                rail_bounds=(-1.,1.),pivots=np.zeros((6,3)))
            arm.pivots[4,0]=1.
            points=np.array([[0.,2.2*sign,0.],[3.,2.*sign,0.],[.2,2.*sign,0.]])
            def start():return reach_limited_start(arm,points,[0.,.4,1.],1.,.005)
            self.assertEqual(start(),.4)
            arm.rail_bounds=(-4.,4.)
            self.assertEqual(start(),0.)
            points[0,1]=2.001*sign
            self.assertEqual(start(),1.)
            points[0,1]=.1
            self.assertEqual(start(),1.)

    def test_entry_failure_transfers_advice_but_not_screening_to_other_endpoint(self):
        failed,screened=set(),set()
        row=dict(robot_id='arm',tool_symbol='tool',entry_source_u=1.,
                 failure=dict(reason='point_follow_body_or_self_clearance'))
        remember_entry_feedback('curve',row,failed,screened)
        self.assertEqual(failed,{('curve','arm','tool')})
        self.assertFalse(screened)
        trial=dict(kind='transverse_entry',observation_id=1)
        row['failure']['analytic_entry_initializations']=[trial]
        remember_entry_feedback('curve',row,failed,screened)
        self.assertEqual(screened,{('curve','arm','tool',1.)})
        self.assertNotIn(('curve','arm','tool',0.),screened)
        row['failure']['partial_point_follow']={'q7':[[0.]*7]}
        remember_entry_feedback('another',row,failed,screened)
        self.assertNotIn(('another','arm','tool'),failed)

    def test_transverse_entry_obeys_each_rail_and_yields_only_position_solutions(self):
        for side in (-1,1):
            base=np.eye(4)
            base[1,3]=side*1.8
            pivots=np.zeros((6,3))
            pivots[4,0]=1.1
            target=np.array([.3,0.,.5])
            def tip(q):
                tcp=np.array([q[0]+q[2],q[3],q[5]])
                return tcp,np.array([0.,1.,0.]),tcp-[0.,.05,0.]
            def chain(q):
                frames=[np.eye(4) for _ in range(7)]
                frames[2][2,3]=q[4]
                return frames
            arm=SimpleNamespace(joint_count=6,rail_sign=side,base_zero=base,pivots=pivots,
                                transforms=chain,process_point=tip)
            lo=np.array([-.45]+[-2.]*6)
            hi=np.array([.22]+[2.]*6)
            seeds=list(transverse_entry_seeds(arm,target,lo,hi,lambda:True))
            self.assertGreater(len(seeds),1)
            observation=dict(valid=False,self_clearance_m=.00096,minimum_body_m=.0012)
            refined=list(transverse_entry_seeds(arm,target,lo,hi,lambda:True,lambda:observation))
            self.assertGreater(len(refined),len(seeds))
            self.assertLessEqual(len(refined),5*len(seeds))
            # Linkage interference should trigger elbow changes even at the rail limit.
            self.assertAlmostEqual(seeds[0][4],.05,places=3)
            for drop in (.075,.10):
                self.assertTrue(any(abs(q[4]-drop)<.0005 and abs(q[0]-seeds[0][0])<.0005
                                    for q in refined))
            for q in refined:
                self.assertTrue(np.all((lo<=q)&(q<=hi)))
                self.assertLessEqual(np.linalg.norm(tip(q)[0]-target),.0005)
            observation['minimum_body_m']=0.
            np.testing.assert_allclose(list(transverse_entry_seeds(
                arm,target,lo,hi,lambda:True,lambda:observation)),seeds)
            for q in seeds:
                self.assertTrue(np.all((lo<=q)&(q<=hi)))
                self.assertLessEqual(np.linalg.norm(tip(q)[0]-target),.0005)
            self.assertEqual(list(transverse_entry_seeds(arm,target,lo,hi,lambda:False)),[])
            self.assertEqual(list(transverse_entry_seeds(arm,base[:3,3],lo,hi,lambda:True)),[])

    def test_turn_once_per_parked_heading_not_per_soft_orientation(self):
        park=[.5]+[0.]*6
        candidate=dict(robot_id='r',tool_symbol='a',entry_source_u=0.,entry_search_domain='registered_axes',
                       point_follow_seed_q7=park)
        key=parked_turn_key(candidate,park)
        self.assertEqual(key,('r','a',0.))
        for change in (dict(entry_source_u=1.),dict(tool_symbol='b'),dict(robot_id='r2')):
            self.assertNotEqual(key,parked_turn_key(dict(candidate,**change),park))
        self.assertEqual(parked_turn_key(dict(candidate,axial_roll_rad=.2),park),key)
        self.assertIsNone(parked_turn_key(dict(candidate,relative_seed={'projected_from_robot':'r2'}),park))
        self.assertIsNone(parked_turn_key(candidate,[.6]+[0.]*6))

    def test_exact_key_includes_scene_tool_motion_and_search_options(self):
        row=dict(robot_id='arm',tool_symbol='tip',seed_q7=[0]*7,rail_controls_m=[0]*4,
                 axial_roll_rad=0,world_tilt_rotvec_rad=[0]*3,entry_direction_field='curve',
                 entry_world_rotation_offset_rad=[0]*3,continuous_branch_rank=0,entry_source_u=0,
                 entry_search_domain='registered_axes',point_follow_seed_q7=[0]*7,
                 point_follow_orientation_profile={'source_u':[0,1]})
        def key(scene='a',revision='r',rail=0.,flag=True,**kw):
            return entry_ik_key('path',scene,revision,dict(row,**kw),[rail]*4,[flag])
        self.assertIsNotNone(key())
        for other in (key(scene='b'),key(revision='s'),key(rail=.001),key(flag=False),
                      key(tool_symbol='tip2'),key(point_follow_seed_q7=[.001]*7),
                      key(entry_source_u=1),key(point_follow_orientation_profile=None)):
            self.assertNotEqual(key(),other)
        self.assertIsNone(key(relative_seed={'projected_from_robot':'left'}))

    def test_never_close_pending_or_partial_work(self):
        trial=dict(kind='normal_ls',reason='point_follow_position')
        failure=dict(reason='point_follow_position',source_u=0.,analytic_entry_initializations=[trial])
        row=dict(entry_ik_key='a',entry_source_u=0.,status='kinematic_failure',failure=failure)
        self.assertEqual(closed_entry_ik(row),'a')
        self.assertIsNone(closed_entry_ik(dict(row,status='search_pending')))
        for change in (dict(source_u=1.),dict(partial_point_follow={'q7':[[1]*7]}),
                       dict(analytic_entry_initializations=[dict(trial,observation_id=1)]),
                       dict(point_search_state={'pending':True}),dict(analytic_entry_initializations=[])):
            self.assertIsNone(closed_entry_ik(dict(row,failure=dict(failure,**change))))


def setup_entries(n):
    robots = {f"cell-{i}": {"initial_q7": [i/10,0,0,0,0,0,0]} for i in range(n)}
    entries = [dict(robot_id=r, q7=q["initial_q7"], tool_symbol=t,
                    distance_to_reference_m=1.01) for r,q in robots.items() for t in ("a","b")]
    return entries, robots


class TargetOrder(unittest.TestCase):
    def test_release_only_bound_locked_pair_and_preserve_rail_and_wrist(self):
        from curve_mode_planner import release_shoulder_elbow
        lo=np.array([-2.,-1.,-1.2,-.9,-3.,-4.,-5.])
        hi=np.array([1.,2.,.8,1.5,3.,4.,5.])
        start=np.array([.7,1.,-.5,.7,.3,.8,.9])
        stalled=start.copy()
        stalled[2]=lo[2]
        self.assertIsNone(release_shoulder_elbow(start,stalled,lo,hi))
        stalled[3]=hi[3]-1e-9
        q=release_shoulder_elbow(start,stalled,lo,hi)
        np.testing.assert_allclose(q,[.7,1.,-.2,.3,.3,.8,.9])
        self.assertIsNone(release_shoulder_elbow(q,stalled,lo,hi))
        np.testing.assert_allclose(start[2:4],[-.5,.7])

    def test_contact_bridge_after_first_sweep_yields_then_resumes(self):
        tasks=set(range(9))
        history={t:9-t for t in tasks}
        pivot=dict(method='contact_bridge',status='pending',complete_edges=[0])
        result=dict(air_connection_feedback=dict(target_task_id=0,aperture_pivot=pivot),
                    repair_task_selection=dict(selected_task_id=0,attempted_layer='entry_exit'),
                    repair_bridge_attempt_counts={0:27})
        for turn in range(10,14):
            wait=deferred_openings(result,tasks,{0},history)
            self.assertEqual(wait,{0:13} if turn<13 else {})
            previous=result['repair_task_selection']['attempted_layer']
            selected=next_repair_task(tasks,{0},history,previous,wait)
            self.assertEqual(selected,18-turn if turn<13 else 0)
            result['repair_task_selection']=dict(selected_task_id=selected,attempted_layer='along',
                opening_retry_turn=wait,previous_task_last_attempt_sequence=history.copy())
            history[selected]=turn
        self.assertEqual(pivot['complete_edges'],[0])

    def test_contact_delay_clears_on_progress_or_end_of_along_queue(self):
        pivot=dict(method='contact_bridge',status='pending',complete_edges=[0])
        r=dict(air_connection_feedback=dict(target_task_id='a',aperture_pivot=pivot),
               repair_task_selection=dict(selected_task_id='a',attempted_layer='entry_exit',
                    previous_task_last_attempt_sequence={'b':1},opening_retry_turn={'a':35}),
               repair_bridge_attempt_counts={'a':8})
        def wait(ready):return deferred_openings(r,{'a','b'},ready,{'a':30,'b':1})
        self.assertEqual(wait({'a'}),{'a':32})
        self.assertFalse(wait({'a','b'}))
        pivot['complete_edges']=[1]
        self.assertFalse(wait({'a'}))

    def test_pending_zero_edge_yields_only_while_untouched_curves_exist(self):
        tasks=set(range(101))
        pivot=dict(status='pending',complete_edges=[0,0])
        result=dict(air_connection_feedback=dict(target_task_id=0,aperture_pivot=pivot),
                    repair_task_selection=dict(selected_task_id=0,attempted_layer='entry_exit'),
                    repair_bridge_attempt_counts={0:6})
        history={0:12}
        self.assertEqual(deferred_openings(result,tasks,{0},history),{0:43})
        self.assertEqual(deferred_openings(result,tasks,{0},{i:i+1 for i in tasks}),{})
        self.assertEqual(deferred_openings(result,{0},{0},history),{})
        pivot['complete_edges']=[0,1]
        self.assertFalse(deferred_openings(result,tasks,{0},history))
        pivot['complete_edges']=[0]
        result['air_connection_feedback']['newly_connected_task_ids']=[2]
        self.assertFalse(deferred_openings(result,tasks,{0},history))

    def test_resume_interior_entry_with_unfinished_contact(self):
        import curve_mode_planner as cp
        u=np.linspace(0,1,11)
        points=np.zeros((11,3));points[:,0]=u*.04
        q=np.zeros((11,7));q[:,:3]=points
        arm=SimpleNamespace(point_and_jacobian=lambda x:(x[:3],None,np.eye(3,7),None),
            process_point=lambda x:(x[:3],None,None),tool=lambda _:np.eye(4),
            limits_rad=np.tile([-1.,1.],(6,1)),spray_axis=np.array([0.,0.,1.]))
        planner=cp.CurveModePlanner.__new__(cp.CurveModePlanner)
        planner.curves={'p':SimpleNamespace(reference_revision='r')}
        planner.generator=SimpleNamespace(config={'rail_bounds_m':{'a':[-1.,1.]}},
            bindings={},arm=lambda *_:arm)
        planner.spacing=.005;planner.continuity=.35;planner.process_speed=.6
        planner.rail_speed=.35;planner.velocity_limits=np.ones(6)
        sample=dict(u=u,points_m=points,arc_progress=u,arc_length_m=u*.04,
            rejected_optional_source_u=[],optional_source_resolution_m=1e-7)
        pending=dict(phase='feedback',identity=dict(context=dict(source_u=u[7])))
        partial=dict(source_u=u[:7].tolist(),q7=q[:7].tolist(),entry_source_u=u[2],
            point_predecessor_qp_action=pending)
        with patch.object(cp,'_reference_samples',return_value=sample),patch.object(cp,'_tcp_axis_radii',return_value=np.ones(6)):
            result=planner.generate_point_follow('p','a','tool',q[2],np.zeros(4),
                seed_progress=u[2],fixed_entry_q=q[2],saved_partial=partial,
                validity_callback=lambda x:dict(valid=True,observation_id=1),
                repair_nullspace=True,budget_available=lambda:True)
        self.assertEqual(result.status,'proposed')
        self.assertEqual(result.metadata['relieved_follow']['method'],'terminal_nullspace')
        self.assertEqual(result.metadata['relieved_follow']['anchor_u'],u[2])
        np.testing.assert_allclose(result.q,q,atol=1.e-8)
        self.assertFalse(result.metadata['geometry_verified'])
        self.assertNotIn('point_predecessor_qp_action',result.metadata)

    def test_terminal_projection_both_directions(self):
        arm=SimpleNamespace(point_and_jacobian=lambda q:(q[:3],None,np.eye(3,7),None))
        limits=np.tile([-1.,1.],(7,1))
        p=np.zeros((11,3));p[:,0]=np.arange(11)*.02
        for order in (list(range(11)),list(range(10,-1,-1))):
            states=np.zeros((11,7));states[:,:3]=p
            states[order[7:]]=np.nan
            before=states.copy();calls=[]
            def check(q):
                calls.append(q.copy())
                return dict(valid=abs(q[0]-p[order[-1],0])>.001 or q[3]>.03,observation_id=len(calls))
            args=(arm,order,7,p,states,limits,.1,check)
            self.assertIsNone(terminal_follow(*args,lambda:False))
            self.assertFalse(calls)
            rec=terminal_follow(*args,None)
            self.assertAlmostEqual(calls[0][0],p[order[-1],0])
            self.assertEqual(rec['stop'],11)
            self.assertTrue(rec['nodes'][-1][3]>.03)
            np.testing.assert_allclose(np.array(rec['nodes'])[:,:3],p[order[rec['anchor']+1:]],atol=1e-7)
            np.testing.assert_equal(states,before)
            self.assertIsNone(terminal_follow(*args[:-1],lambda q:dict(valid=False),None))
            self.assertIsNone(terminal_follow(arm,[4,3,2,1,0,5,6,7,8,9,10],7,p,states,limits,.1,check,None))

    def test_interrupted_follow_needs_an_ordered_checked_interval(self):
        prefix=dict(geometry_checked_nodes_only=True,source_u=[0.,.4,.81],q7=[[0]*7]*3)
        failure=dict(reason='search_budget_pending',partial_point_follow=prefix)
        row=dict(status='search_pending',failure=failure)
        self.assertEqual(interrupted_follow_span(row),.81)
        for changes in [dict(source_u=[.1,.5,.7]),dict(source_u=[0.,.6,.6]),
                        dict(source_u=[0.,1.]),dict(geometry_checked_nodes_only=False)]:
            modified=dict(failure,partial_point_follow=dict(prefix,**changes))
            self.assertEqual(interrupted_follow_span(dict(row,failure=modified)),0.)
        self.assertEqual(interrupted_follow_span(dict(row,status='geometry_guided_failure')),0.)
        self.assertEqual(interrupted_follow_span(dict(row,failure=dict(failure,reason='body_collision'))),0.)

    def test_checked_first_pass_gets_one_priority_turn_per_task(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'paper_closed_loop/r/cold_modes/s/generation'
            path.mkdir(parents=True)
            def attempt(robot,span):
                partial=dict(geometry_checked_nodes_only=True,source_u=[0.,span],q7=[[0]*7]*2)
                return dict(robot_id=robot,tool_symbol='port',status='search_pending',
                            failure=dict(reason='search_budget_pending',partial_point_follow=partial))
            data=dict(profile_id='p',records=[dict(task_id='x',attempts=[attempt('alpha',.68),attempt('beta',.84)])])
            (path/'process_modes.json').write_text(json.dumps(data),encoding='utf8')
            provider=dict(profile_id='p',attempt_counts={'x':1},
                          attempted_entry_seeds=[dict(task_id='x',last_output=str(path))])
            seen=set()
            self.assertIsNone(advance_interrupted_follow(provider,{'y'},seen,tmp))
            best=advance_interrupted_follow(provider,{'x'},seen,tmp)
            self.assertEqual((best['task'],best['robot_id'],best['point_count']),('x','beta',2))
            self.assertIsNone(advance_interrupted_follow(provider,{'x'},seen,tmp))
            self.assertIsNone(advance_interrupted_follow(dict(provider,profile_id='q'),{'x'},set(),tmp))
            self.assertIsNone(advance_interrupted_follow(dict(provider,attempt_counts={'x':2}),{'x'},set(),tmp))
            data['records'][0]['attempts'][1]['failure']['observation']=dict(
                body_scenarios=[dict(clearance_m=.0007,pair=['LINK03','door'])])
            (path/'process_modes.json').write_text(json.dumps(data),encoding='utf8')
            provider['attempt_counts']['x']=2
            self.assertEqual(advance_interrupted_follow(provider,{'x'},seen,tmp)['prior_pass'],2)
            self.assertIsNone(advance_interrupted_follow(provider,{'x'},seen,tmp))
            provider['attempt_counts']['x']=3
            self.assertIsNone(advance_interrupted_follow(provider,{'x'},set(),tmp))
            prefix=data['records'][0]['attempts'][1]['failure']['partial_point_follow']
            prefix['point_predecessor_qp_action']=dict(phase='done',whole_state_accepted=False)
            (path/'process_modes.json').write_text(json.dumps(data),encoding='utf8')
            self.assertEqual(advance_interrupted_follow(provider,{'x'},seen,tmp)['prior_pass'],3)
            provider['attempt_counts']['x']=4
            self.assertIsNone(advance_interrupted_follow(provider,{'x'},set(),tmp))

    def test_interpolation_failure_is_a_repair_seed_only(self):
        def attempt(error,order=True):
            return dict(robot_id='arm',tool_symbol='t',status='process_not_accepted',
                failure=dict(reason='interpolated_position',original_error_m=error),
                point_proposal=dict(geometry_checked_nodes_only=True,
                    original_process_order_preserved=order,source_u=[0,.5,1],q7=[[0]*7]*3))
        pool={}
        rows=[dict(task_id='x',attempts=[attempt(.003),attempt(.002),attempt(.0016,False)])]
        self.assertEqual(follow_frontier({},rows,{'x':1},pool),{})
        self.assertEqual(pool['x']['edge/arm/t']['edge_error_m'],.002)

    def test_half_trace_seeds_repair_without_priority(self):
        def fragment(b):
            return dict(robot_id='r',tool_symbol='t',status='search_pending',
                        failure=dict(reason='search_budget_pending',partial_point_follow=dict(
                            geometry_checked_nodes_only=True,source_u=[.25,b],q7=[[0]*7]*2)))
        pool={}
        rows=[dict(task_id=k,attempts=[fragment(b)]) for k,b in [('x',.8),('y',.74)]]
        self.assertEqual(follow_frontier({},rows,{'x':1,'y':1},pool),{})
        self.assertEqual(set(pool),{'x'})
        self.assertAlmostEqual(pool['x']['interior']['span'],.55)

    def test_keep_complementary_endpoints_even_if_shorter(self):
        def attempt(tool,a,b):
            return dict(robot_id='arm',tool_symbol=tool,status='search_pending',
                failure=dict(reason='search_budget_pending',partial_point_follow=dict(
                    geometry_checked_nodes_only=True,source_u=[a,b],q7=[[0]*7]*2)))
        pool={}
        front=follow_frontier({},[dict(task_id='x',attempts=[attempt('A',.04,.96),
            attempt('B',0.,.85),attempt('C',.2,1.),attempt('D',0.,.7)])],{'x':1},pool)
        self.assertEqual(front['x']['tool_symbol'],'A')
        self.assertEqual({k:v['tool'] for k,v in pool['x'].items()},
                         {'start':'B','end':'C','interior':'A'})
        self.assertNotIn('q7',front['x'])

    def test_late_progress_requires_new_verified_span_and_yields_after_priority(self):
        seen=set()
        frontier={}
        def tick(n,span):
            nonlocal frontier
            partial=dict(geometry_checked_nodes_only=True,source_u=[0.,span],q7=[[0]*7]*2)
            a=dict(robot_id='arm',tool_symbol='tip',status='search_pending',
                   failure=dict(reason='search_budget_pending',partial_point_follow=partial))
            frontier=follow_frontier(frontier,[dict(task_id='x',attempts=[a])],{'x':n})
            provider=dict(follow_frontier=frontier,attempt_counts={'x':n})
            return advance_interrupted_follow(provider,{'x'},seen,'.')
        self.assertIsNone(tick(3,.55))
        self.assertEqual(tick(4,.79)['source_span'],.79)
        self.assertIsNone(tick(4,.79))
        self.assertIsNone(tick(5,.80))
        self.assertIsNone(tick(6,.79))
        self.assertEqual(tick(7,.83)['prior_pass'],7)
        self.assertTrue(all(len(pair)==2 for pair in seen))

    def test_link_relief_preserves_entry_and_observes_each_replacement(self):
        J=np.zeros((3,7));J[:,:3]=np.eye(3);J[:,4:]=np.eye(3)
        arm=SimpleNamespace(virtual_extension_m=.05,process_point=lambda q:(J@q,),
            point_and_jacobian=lambda q:(J@q,None,J,None))
        points=np.zeros((14,3));points[:,0]=np.arange(14)*.01
        states=np.zeros((14,7));states[:,0]=points[:,0]
        bounds=np.tile([-2.,2.],(7,1))
        close=dict(body_scenarios=[dict(pair=['LINK04','wall'],clearance_m=.0011)])
        original=states.copy()
        def attempt(order,entry,check,available=None):
            return relieved_follow(arm,order,10,entry,points,states,[{}]*6+[close]*4,
                                   bounds,.35,check,available)
        for order in (list(range(14)),list(reversed(range(14)))):
            proposed=[]
            def check(q):
                proposed.append(q)
                return dict(valid=True,observation_id=len(proposed))
            result=attempt(order,order[0],check)
            self.assertEqual(result['stop'],14)
            self.assertEqual(result['onset'],6)
            self.assertEqual(len(proposed),13-result['anchor'])
            self.assertLess(abs(proposed[-1][0]-states[order[result['anchor']],0]),.001)
            for q,i in zip(proposed,order[result['anchor']+1:]):
                self.assertLess(np.linalg.norm(J@q-points[i]),.0005)
            self.assertIsNone(attempt(order,order[0],lambda q:dict(valid=False)))
            self.assertIsNone(attempt(order,order[0],check,lambda:False))
            np.testing.assert_array_equal(states,original)


    def test_distance_uses_final_endpoint_and_selected_nozzle(self):
        from generate_remaining_process_modes import entry_lengths,entry_order
        a={'q7':[0.]*7}
        origins={('a',tuple(a['q7'])):np.array([0.,0.,0.]),
                 ('b',tuple(a['q7'])):np.array([.8,0.,0.])}
        curve=SimpleNamespace(eval=lambda u:np.column_stack((u,u*0,u*0)))
        choices=entry_lengths([(a,'a',.8,0.),(a,'b',.8,.9),(a,'a',.1,.1)],curve,origins)
        self.assertEqual([row[3]for row in choices],[.8,0.,.1])
        self.assertLess(entry_order(True,.8,.005,-10),entry_order(False,0.,.005,10))
        self.assertLess(entry_order(False,.001,.005,-10),entry_order(False,.003,.005,10))
        self.assertLess(entry_order(False,.104,.005,-10),entry_order(False,.106,.005,10))
        self.assertLess(entry_order(False,.104,.005,10),entry_order(False,.102,.005,-10))
        self.assertEqual(entry_lengths([],curve,origins),[])

    def test_entry_tail_needs_both_edge_and_arc_progress(self):
        from generate_remaining_process_modes import reserve_entry_tail
        rows={n:dict(allocated_wall_s=30.,allocated_fresh_queries=100,
                     actual_kinematic_attempts=int(n!='c')) for n in ('a','b','c')}
        for done,fraction in [(8,.2),(2,.8),(10,1.)]:
            reserve_entry_tail(rows,'a',done,10,fraction,95,26.)
            self.assertNotIn('entry_share',rows['a'])
        reserve_entry_tail(rows,'a',8,10,.8,95,26.)
        self.assertEqual(rows['a']['entry_share']['borrowed_queries'],19)
        reserve_entry_tail(rows,'a',9,10,.9,118,33.)
        self.assertEqual(rows['a']['allocated_fresh_queries'],119)
        self.assertEqual(rows['b']['allocated_fresh_queries'],100)
        self.assertEqual(sum(r['allocated_fresh_queries'] for r in rows.values()),300)
        self.assertAlmostEqual(sum(r['allocated_wall_s'] for r in rows.values()),90.)

    def test_transfer_requires_real_progress_and_preserves_query_and_time_limits(self):
        budgets={n:dict(allocated_wall_s=30.,allocated_fresh_queries=97,
                        actual_kinematic_attempts=int(n=='a')) for n in ('a','b','c')}
        hint=dict(both_endpoints_checked=True)
        reserve_nearby_follow(budgets,'a',39,120,79,transfer=hint)
        self.assertNotIn('nearby_share',budgets['a'])
        reserve_nearby_follow(budgets,'a',74,120,75,transfer=hint)
        granted=budgets['a']['nearby_share']
        self.assertEqual(granted['source'],'transferred_posture')
        self.assertGreaterEqual(budgets['a']['allocated_fresh_queries'],120)
        self.assertTrue(all(v['allocated_fresh_queries']>=33 for v in budgets.values()))
        self.assertEqual(sum(v['allocated_fresh_queries'] for v in budgets.values()),291)
        self.assertAlmostEqual(sum(v['allocated_wall_s'] for v in budgets.values()),90.)
        old=dict(budgets['a'])
        reserve_nearby_follow(budgets,'a',112,120,161,transfer=hint)
        self.assertEqual(old,budgets['a'])

    def test_single_endpoint_transfer_waits_until_two_thirds_and_excludes_busy_ports(self):
        budgets={n:dict(allocated_wall_s=30.,allocated_fresh_queries=97,
                        actual_kinematic_attempts=int(n!='c')) for n in ('a','b','c')}
        reserve_nearby_follow(budgets,'a',79,120,91,transfer={})
        self.assertNotIn('nearby_share',budgets['a'])
        reserve_nearby_follow(budgets,'a',80,120,92,transfer={})
        self.assertEqual(budgets['b']['allocated_fresh_queries'],97)
        self.assertEqual(budgets['c']['allocated_fresh_queries'],33)
        self.assertFalse(budgets['a']['nearby_share']['both_endpoints_checked'])

    def test_arm_transfer_tail_uses_recent_cost_without_growing_task_budget(self):
        budgets={n:dict(allocated_wall_s=30.,allocated_fresh_queries=76,
                        actual_kinematic_attempts=int(n=='a'))for n in 'abc'}
        hint=dict(projected_from_robot='other')
        reserve_nearby_follow(budgets,'a',12,18,70,transfer=hint)
        self.assertEqual(budgets['a']['allocated_fresh_queries'],111)
        reserve_nearby_follow(budgets,'a',15,18,109,transfer=hint)
        self.assertEqual(budgets['a']['allocated_fresh_queries'],148)
        self.assertTrue(all(v['allocated_fresh_queries']>=26 for v in budgets.values()))
        self.assertEqual(sum(v['allocated_fresh_queries']for v in budgets.values()),228)
        self.assertAlmostEqual(sum(v['allocated_wall_s']for v in budgets.values()),90.)
        reserve_nearby_follow(budgets,'a',16,18,145,transfer=hint)
        self.assertEqual(budgets['a']['allocated_fresh_queries'],148)

    def test_dense_geometry_cost_limited_by_wall_before_queries(self):
        budgets={n:dict(allocated_wall_s=60.,allocated_fresh_queries=200,
                        actual_kinematic_attempts=int(n=='a'))for n in ('a','b','c')}
        reserve_nearby_follow(budgets,'a',30,100,30,elapsed=50.)
        self.assertNotIn('nearby_share',budgets['a'])
        reserve_nearby_follow(budgets,'a',50,100,30,elapsed=48.)
        self.assertEqual(budgets['a']['nearby_share']['limiting_resource'],'time')
        self.assertAlmostEqual(budgets['a']['allocated_wall_s'],96.)
        self.assertEqual(sum(b['allocated_fresh_queries'] for b in budgets.values()),600)
        self.assertAlmostEqual(sum(b['allocated_wall_s']for b in budgets.values()),180.)
        self.assertTrue(all(b['allocated_wall_s']>=20. for b in budgets.values()))

    def test_unchanged_when_remaining_points_fit(self):
        budgets={n:dict(allocated_wall_s=60.,allocated_fresh_queries=200,
                        actual_kinematic_attempts=int(n=='a'))for n in ('a','b','c')}
        reserve_nearby_follow(budgets,'a',95,100,170,elapsed=49.)
        self.assertNotIn('nearby_share',budgets['a'])

    def test_predict_completed_port_work_within_existing_limits(self):
        budgets={n:dict(allocated_wall_s=60.,allocated_fresh_queries=199,
                        actual_kinematic_attempts=int(n=='a'))for n in ('a','b','c')}
        reserve_nearby_follow(budgets,'a',72,196,150)
        self.assertEqual(budgets['a']['allocated_fresh_queries'],409)
        self.assertEqual(sum(b['allocated_fresh_queries']for b in budgets.values()),597)
        self.assertAlmostEqual(sum(b['allocated_wall_s']for b in budgets.values()),180.)
        self.assertTrue(all(b['allocated_fresh_queries']>=67 for b in budgets.values()))
        before=str(budgets)
        reserve_nearby_follow(budgets,'a',130,196,370)
        self.assertEqual(str(budgets),before)

    def test_reserve_no_lending_from_in_progress_ports(self):
        budgets={n:dict(allocated_wall_s=40.,allocated_fresh_queries=101,
                        actual_kinematic_attempts=int(n!='c'))for n in ('a','b','c')}
        reserve_nearby_follow(budgets,'a',3,196,94)
        self.assertNotIn('nearby_share',budgets['a'])
        reserve_nearby_follow(budgets,'a',66,196,94)
        self.assertEqual(budgets['b']['allocated_fresh_queries'],101)
        self.assertEqual(budgets['c']['allocated_fresh_queries'],34)
        self.assertEqual(budgets['a']['allocated_fresh_queries'],168)
        self.assertAlmostEqual(sum(b['allocated_wall_s']for b in budgets.values()),120.)

    def rank(self, xyz, settings=None):
        robots = {}
        targets = []
        for name, sign, y, bounds in [('p',-1.,5.,[0.,1.]), ('q',1.,1.,[-1.,0.]),
                                       ('r',1.,1.,[-3.,-1.])]:
            mat=np.eye(4)
            mat[:3,3]=[13.,y,0.]
            robots[name]=dict(world_from_base_zero_m=mat.tolist(),
                e1_world_displacement_per_m=[sign,0.,0.])
            targets.append(dict(robot_id=name,e1_bounds_m=bounds))
        policy=dict(center_y_m=3.,classification_band_m=.001,mode=settings or 'opposite_side_required')
        ranked,scores=order_parked_targets(targets,xyz,robots,policy)
        self.assertEqual([t['robot_id']for t in targets],['p','q','r'])
        return [t['robot_id']for t in ranked],scores

    def test_registered_rail_sign_shift_and_both_ends(self):
        order,scores=self.rank([[11.8,2.9,0.],[11.4,4.,0.]])
        self.assertEqual(order,['r','q','p'])
        self.assertAlmostEqual(scores['q']['max_axial_overrun_m'],.6)
        self.assertAlmostEqual(scores['p']['max_axial_overrun_m'],.6)

    def test_crossing_curve_reparameterization(self):
        a,b=[12.5,2.5,0.],[12.5,4.,0.]
        dense=[a,[12.5,2.51,0.],[12.5,2.52,0.],b]
        self.assertEqual(self.rank([a,b])[0],['q','p','r'])
        self.assertEqual(self.rank([a,b])[0],self.rank(dense[::-1])[0])
        self.assertEqual(self.rank([a,b],'geometry_feasible')[0],['p','q','r'])

    def test_center_band_no_artificial_owner(self):
        self.assertEqual(self.rank([[12.2,3.0002,0.]])[0],['p','q','r'])

    def test_window_progress_guard(self):
        pivot=dict(trials=1,status='pending',complete_edges=[10])
        selection=dict(selected_task_id='a')
        state=dict(air_connection_feedback=dict(target_task_id='a',aperture_pivot=pivot),
                   repair_task_selection=selection)
        advance=lambda:advancing_pivot(state,{'a','b'},{'a'})
        self.assertIsNone(advancing_pivot(state,{'b'},{'a'}))
        selection['pivot_progress']=advance()
        self.assertEqual(selection['pivot_progress']['extensions'],1)
        self.assertIsNone(advance())
        pivot.update(trials=2,complete_edges=[10,11])
        self.assertIsNone(advance())
        pivot.update(trials=1,complete_edges=[18])
        selection['pivot_progress']=advance()
        self.assertEqual(selection['pivot_progress']['extensions'],2)
        pivot['complete_edges']=[19]
        self.assertIsNone(advance())

    def test_closing_turn_only_for_same_progressing_path(self):
        pivot=dict(status='pending',trials=1,complete_edges=[13],path_digest='a',path_edges=14)
        prev=dict(trial=1,edges=12,extensions=2,path_digest='a')
        state=dict(air_connection_feedback=dict(target_task_id='t',aperture_pivot=pivot),
                   repair_task_selection=dict(selected_task_id='t',pivot_progress=prev))
        def advance():return advancing_pivot(state,{'t','other'},{'t'})
        self.assertEqual(advance()['extensions'],3)
        pivot['path_digest']='b'
        self.assertIsNone(advance())
        pivot.update(path_digest='a',path_edges=15)
        self.assertIsNone(advance())
        pivot.update(path_edges=14)
        prev.update(extensions=3)
        self.assertIsNone(advance())

    def test_checked_aperture_cannot_force_another_turn(self):
        state=dict(air_connection_feedback=dict(target_task_id='t',
            aperture_pivot=dict(trials=1,status='checked',complete_edges=[32])),
            repair_task_selection=dict(selected_task_id='t'))
        self.assertIsNone(advancing_pivot(state,{'t','other'},{'t'}))


class FirstApproach(unittest.TestCase):
    def test_only_repeated_exhausted_prefix_pauses(self):
        p=dict(status='exhausted',trials=3,complete_edges=[2,0,0],checked_prefix_digest='first')
        selection=dict(selected_task_id='a')
        r=dict(repair_task_selection=selection,repair_bridge_attempt_counts={'a':9},
               air_connection_feedback=dict(target_task_id='a',aperture_pivot=p))
        def wait():return deferred_openings(r,{'a','b'},{'a'},{'a':10})
        self.assertEqual(wait(),{})
        selection['exhausted_prefixes']=exhausted_prefixes(r,{'a'})
        self.assertEqual(wait(),{'a':19})
        p['checked_prefix_digest']='different path with same edge count'
        self.assertEqual(wait(),{})
        self.assertEqual(exhausted_prefixes(r,set()),{})
        p.update(status='pending',checked_prefix_digest='first')
        self.assertEqual(wait(),{})
        self.assertEqual(exhausted_prefixes(r,{'a'}),{})

    def test_defer_exhausted_opening_only_while_other_curves_are_untouched(self):
        a,b,c='stalled','new','ready'
        tasks={a,b,c}
        pivot=dict(status='exhausted',trials=4,complete_edges=[0]*4)
        result=dict(air_connection_feedback=dict(target_task_id=a,aperture_pivot=pivot),
                    repair_task_selection=dict(selected_task_id=a),repair_bridge_attempt_counts={a:12})
        old={a:6,c:5}
        d=deferred_openings(result,tasks,{a,c},old)
        self.assertEqual(d,{a:15})
        self.assertEqual(next_repair_task(tasks,{a,c},old,'along',d),c)
        self.assertEqual(next_repair_task({a,b},{a},old,'along',d),b)
        self.assertEqual(next_repair_task({a},{a},old,'along',d),a)
        pivot['complete_edges'][-1]=1
        self.assertFalse(deferred_openings(result,tasks,{a,c},old))
        result['repair_task_selection']=dict(selected_task_id=c,opening_retry_turn=d)
        self.assertEqual(deferred_openings(result,tasks,{a,c},old),d)
        self.assertFalse(deferred_openings(result,tasks,{a,c},{a:6,b:7,c:8}))
        self.assertFalse(deferred_openings(result,tasks,{a,c},{a:6,c:14}))

    def test_progressing_and_first_openings_do_not_wait(self):
        p=dict(status='pending',trials=2,complete_edges=[0,0])
        result=dict(air_connection_feedback=dict(target_task_id='a',aperture_pivot=p),
                    repair_task_selection=dict(selected_task_id='a'),repair_bridge_attempt_counts={'a':4})
        self.assertEqual(deferred_openings(result,{'a','b'},{'a'},{'a':1}),{})
        result['repair_bridge_attempt_counts']['a']=1
        p['status']='exhausted'
        self.assertEqual(deferred_openings(result,{'a','b'},{'a'},{'a':1}),{})

    def test_fresh_curve_spacing_does_not_starve_a_stalled_connector(self):
        tasks=set(range(101))
        def choose(history,counts):
            return next_repair_task(tasks,{0},history,'along',bridge_counts=counts)
        self.assertEqual(choose({0:10},{0:1}),0)
        self.assertEqual(choose({0:10,1:11},{0:16}),2)
        self.assertEqual(choose({0:10,1:20},{0:16}),0)
        self.assertEqual(choose({i:i+1 for i in tasks},{0:16}),0)

    def test_full_request_does_not_defer_connections_to_next_sweep(self):
        unresolved=set(range(164))
        old={0:1}
        self.assertEqual(next_repair_task(unresolved,{0},old,"along"),0)
        self.assertEqual(next_repair_task(unresolved,{0},old,"entry_exit"),1)

    def test_fleet_gaps_override_older_inserted_route_without_losing_evidence(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            import paper_cooperative_runtime as runtime
            import paper_cold_modes as cold
            class Selected(Exception):pass
            state=dict(unresolved_task_ids=['old','gap'],
                       repair_task_last_attempt_sequence={'old':1,'gap':5},
                       repair_task_selection=dict(screened_passes=[['old',2]]))
            with patch.object(cold,'user_provider',return_value={}),patch.object(
                    runtime,'counterexample_responses',side_effect=Selected):
                for focus,expected in [(['gap'],'gap'),(['absent'],'old')]:
                    with self.assertRaises(Selected):
                        runtime.prepare_pending_routes(SimpleNamespace(results_dir=B),state,None,object(),None,
                            current_modes=[{'task_id':t} for t in state['unresolved_task_ids']],fleet_pending=focus)
                    move=state['repair_task_selection']
                    self.assertEqual(move['selected_task_id'],expected)
                    self.assertEqual(move['fleet_priority'],expected=='gap')
                    self.assertEqual(move['unresolved_task_ids'],['gap','old'])
                    self.assertEqual(move['screened_passes'],[('old',2)])

    def test_first_probe_reaches_dispatch_without_consuming_follow_evidence(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            import paper_cooperative_runtime as runtime
            import paper_cold_modes as cold
            class Selected(Exception):pass
            state=dict(unresolved_task_ids=['new','stalled','bridge'],
                       repair_task_last_attempt_sequence={'stalled':2,'bridge':1},
                       repair_task_selection=dict(attempted_layer='along',selected_task_id='stalled',
                           previous_task_last_attempt_sequence={'stalled':1},screened_passes=[['stalled',1]]))
            def dispatch():
                with self.assertRaises(Selected):
                    runtime.prepare_pending_routes(SimpleNamespace(results_dir=B),state,None,object(),None,current_modes=[{'task_id':'bridge'}])
                return state['repair_task_selection']
            with patch.object(cold,'user_provider',return_value={}),patch.object(runtime,'counterexample_responses',side_effect=Selected),patch.object(runtime,'advance_interrupted_follow',return_value={'task':'stalled'})as follow,patch.object(runtime,'first_outlet_obstruction')as outlet:
                self.assertEqual(dispatch()['selected_task_id'],'bridge')
                state['repair_task_last_attempt_sequence']['bridge']=3
                fresh=dispatch()
                self.assertTrue(fresh['reserved_first_probe'])
                self.assertEqual(fresh['selected_task_id'],'new')
                self.assertEqual(fresh['screened_passes'],[('stalled',1)])
                follow.assert_not_called()
                outlet.assert_not_called()
                state['repair_task_last_attempt_sequence']['new']=4
                state['unresolved_task_ids']=['new','stalled']
                self.assertEqual(dispatch()['selected_task_id'],'stalled')
                follow.assert_called_once()

    def test_first_probe_after_retry_survives_connection_turns(self):
        pool={'retry','new'}
        history={'retry':9}
        info=dict(selected_task_id='retry',attempted_layer='along',
                  previous_task_last_attempt_sequence={'retry':7,'new':0})
        self.assertTrue(fresh_curve_turn(pool,history,info))
        self.assertFalse(fresh_curve_turn(pool,history,dict(info,previous_task_last_attempt_sequence={})))
        bridge=dict(attempted_layer='entry_exit',selected_task_id='connecting',first_probe_due=True)
        self.assertTrue(fresh_curve_turn(pool,history,bridge))
        self.assertFalse(fresh_curve_turn(pool,dict(history,new=11),bridge))
        self.assertFalse(fresh_curve_turn(set(),history,bridge))

    def test_outlet_retry_yields_one_turn_without_erasing_evidence(self):
        missing={'stalled','fresh','prior'}
        history={'stalled':12,'prior':11}
        last=dict(selected_task_id='stalled',attempted_layer='along')
        self.assertEqual(outlet_retry_pool(missing,history,last),{'fresh','prior'})
        self.assertEqual(outlet_retry_pool(missing,dict(history,fresh=13),last),missing)
        self.assertEqual(outlet_retry_pool(missing,history,dict(last,attempted_layer='entry_exit')),missing)
        self.assertEqual(outlet_retry_pool(missing,history,{}),missing)
        self.assertIn('stalled',outlet_retry_pool(missing,history,dict(last,selected_task_id='prior')))
        self.assertEqual(next_repair_task({'a','b'},{'a'},{'a':1,'b':4},'entry_exit',{'a'}),'b')

    def test_alternation_with_stalled_connections(self):
        old={}
        seen=[]
        layer=None
        for index in range(8):
            task=next_repair_task({1,2,3,4},{2,3,5},old,layer)
            seen.append(task)
            old[task]=index+1
            layer="along" if task in {1,4} else "entry_exit"
        self.assertEqual(seen,[2,1,3,4]*2)
        self.assertEqual(next_repair_task({2,3},{2,3},old,"entry_exit"),2)
        self.assertEqual(next_repair_task({1,4},set(),old,"along"),1)

    def test_oriented_base_limited_rotation(self):
        base=np.eye(4)
        base[:3,3]=[4.,1.,0.]
        base[:2,:2]=[[0,-1],[1,0]]
        arm=SimpleNamespace(transforms=lambda q:[base],pivots=np.zeros((1,3)),
                            axes=np.array([[0.,0.,1.]]),process_point=lambda q:(np.array([4.,2.,3.]),))
        park=np.array([1.,0.,.7])
        lo=np.array([0.,-5.,-1.])
        hi=np.array([2.,1.,1.])
        target=target_facing_seed(arm,[3.,1.,0.],park,lo,hi)
        np.testing.assert_allclose(target,[1.,-1.5*np.pi,.7])
        np.testing.assert_array_equal(park,[1.,0.,.7])
        self.assertIsNone(target_facing_seed(arm,[4.,1.,2.],park,lo,hi))

    def test_arm_count_and_nearest_access(self):
        for n in (1,2,4,6):
            entries,robots = setup_entries(n)
            result = cold_search_order(entries,robots,.005,n*400)
            self.assertTrue(result["connection_required"])
            self.assertEqual(len(result["options"]),n*2)
            self.assertTrue(all(o["query_share"]==200 for o in result["options"]))
            entries[0]["distance_to_reference_m"] = 1.
            self.assertIsNone(cold_search_order(entries,robots,.005,n*400))

    def test_keep_actual_corridor(self):
        entries,robots = setup_entries(3)
        entries[1]["q7"] = [.05,0,0,0,0,0,0]
        self.assertIsNone(cold_search_order(entries,robots,.005,200))

    def test_transfer_only_once_and_never_exhaust_other_outlets(self):
        budgets = {k:dict(allocated_fresh_queries=99,actual_kinematic_attempts=0) for k in "abc"}
        budgets["a"]["actual_kinematic_attempts"]=1
        lend_unused_queries(budgets,"a",65,99,99)
        lend_unused_queries(budgets,"a",66,99,75)
        self.assertEqual(budgets["a"]["allocated_fresh_queries"],99)
        lend_unused_queries(budgets,"a",66,99,99)
        lend_unused_queries(budgets,"a",67,99,132)
        self.assertEqual(budgets["a"]["allocated_fresh_queries"],165)
        budgets["b"]["actual_kinematic_attempts"]=1
        lend_unused_queries(budgets,"b",120,180,99)
        self.assertEqual(sum(row["allocated_fresh_queries"] for row in budgets.values()),297)
        self.assertGreaterEqual(min(row["allocated_fresh_queries"] for row in budgets.values()),50)

    def test_no_lending_against_work_already_started(self):
        budgets={k:dict(allocated_fresh_queries=40,actual_kinematic_attempts=1) for k in "abc"}
        lend_unused_queries(budgets,"c",36,40,40)
        self.assertEqual([b["allocated_fresh_queries"] for b in budgets.values()],[40]*3)

