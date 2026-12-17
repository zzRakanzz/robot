from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
import glueplan
from glueplan._engine.workspace.abb_planner_release.backend.sdk_candidate_expansion import (
    removable_excursions,select_execution_expansions,partial_service,execution_reach_screen,rail_insertion)
from glueplan._engine.workspace.abb_planner_release.backend.sdk_reach_envelope import (
    rail_envelope,point_rail_windows)
from test_candidate_expansion import fixture
B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from schedule_current_execution import CurrentPairGeometry


class ReachTests(TestCase):
    def test_ordered_rail_insertion(self):
        windows=[(.7,.8),(.1,.3)]
        self.assertAlmostEqual(rail_insertion(windows,[(0.,1.,1.)])['delta_lower_bound_m'],.8)
        self.assertAlmostEqual(rail_insertion(windows[::-1],[(0.,1.,1.)])['delta_lower_bound_m'],0.)
        self.assertAlmostEqual(rail_insertion(windows,[(0.,0.,0.)])['travel_lower_bound_m'],1.4)
        self.assertEqual(rail_insertion(windows,[(0.,0.,0.),(1.,0.,1.)])['slot'],1)

    def test_shorter_insertion_can_outrank_nearer_rail_without_certifying_motion(self):
        args=fixture()
        args[4]['curve']=['arm_0','arm_1']
        def reach(delta):
            return {'t':dict(excluded=False,reach_margin_m=.5,radius_m=1.,
                             rail_insertion=dict(delta_lower_bound_m=delta,slot=0))}
        out=select_execution_expansions(*args,reach={('curve','arm_1'):reach(1.),('curve','arm_0'):reach(0.)})
        self.assertEqual(out[0]['target_robot_id'],'arm_0')
        self.assertFalse(out[0]['joint_verified'])

    def test_joint_pair_maximum_at_endpoint_and_periodic_interior(self):
        arm=NS(pivots=[[0.,0.,0.],[1.,0.,0.]],axes=[[0.,0.,1.],[0.,0.,2.]],
            mount=np.eye(4),physical_tip=np.array([1.,1.,0.]),virtual_extension_m=0.,
            spray_axis=np.array([0.,0.,1.]),base_zero=np.eye(4),rail_sign=1.,
            rail_bounds=(0.,0.),limits_rad=[[-1.,1.],[0.,.1]])
        model=rail_envelope(arm)
        self.assertAlmostEqual(model['radius_m'],np.sqrt(2.))
        self.assertTrue(point_rail_windows(model,[[1.6,0.,0.]],tolerance_m=.0015)['excluded'])
        arm.limits_rad[1]=[2.,3.]
        self.assertAlmostEqual(rail_envelope(arm)['radius_m'],2.)
        arm.limits_rad[1]=[-.3,-.1]
        self.assertAlmostEqual(rail_envelope(arm)['radius_m'],np.sqrt(2+2*np.sin(.6)))

    def test_joint_limit_bound_contains_forward_kinematics(self):
        rng=np.random.default_rng(775)
        for n in [2,3,6,8]:
            for _ in range(12):
                limits=np.sort(rng.uniform(-3.2,3.2,(n,2)),axis=1)
                arm=NS(pivots=rng.normal(size=(n,3)),axes=rng.normal(size=(n,3)),
                    mount=np.eye(4),physical_tip=rng.normal(size=3),virtual_extension_m=.05,
                    spray_axis=np.array([0.,0.,1.]),base_zero=np.eye(4),rail_sign=-1.,
                    rail_bounds=(-1.,1.),limits_rad=limits)
                model=rail_envelope(arm)
                for q in [limits[:,0],limits[:,1],*rng.uniform(*limits.T,size=(10,n))]:
                    p=arm.physical_tip+arm.virtual_extension_m*arm.spray_axis
                    for k in reversed(range(n)):
                        c=arm.pivots[k];axis=arm.axes[k];v=p-c
                        u=axis/np.linalg.norm(axis);a=q[k]*np.linalg.norm(axis)
                        p=c+v*np.cos(a)+np.cross(u,v)*np.sin(a)+u*(u@v)*(1-np.cos(a))
                    self.assertLessEqual(np.linalg.norm(p-model['anchor_m']),model['radius_m']+1.e-9)

    def test_cold_screen_uses_selected_interval_and_preserves_anchor_identity(self):
        from glueplan._engine.workspace.abb_planner_release.backend.sdk_reach_envelope import screen_processing_choices
        def arm(robot,tool):
            return NS(pivots=[[0,0,0]],axes=[[0,0,1]],physical_tip=np.array([.2 if tool=='short' else 1.,0.,0.]),
                virtual_extension_m=.05,spray_axis=np.array([1.,0.,0.]),mount=np.eye(4),
                base_zero=np.eye(4),rail_sign=-1.,rail_bounds=[-5.,5.])
        a,b=[(None,None,None,k)for k in ('short','long')]
        points=[[0.,0.,0.],[-1.,0.,0.]]
        out,proof=screen_processing_choices([a,b],arm,'arm',[0.,.2],points,.0015)
        self.assertEqual(len(out),1)
        self.assertIs(out[0],b)
        self.assertEqual(proof['short']['limiting_node'],1)
        self.assertFalse(proof['long']['geometric_verification'])
        self.assertEqual(screen_processing_choices([a,b],arm,'arm',[0.,1.],points,.0015)[0],[a,b])
        self.assertEqual(screen_processing_choices([a,b],arm,'arm',[0.,.2],[[2.,0.,0.]],.0015)[0],[])

    def test_reach_screen_uses_registered_station_tools(self):
        station=NS(tool_variants={'short':{},'long':{}})
        def arm(robot,symbol):
            return NS(pivots=[[0,0,0]],axes=[[0,0,1]],physical_tip=np.array([.3 if symbol=='short' else 1.,0.,0.]),
                virtual_extension_m=.05,spray_axis=np.array([1.,0.,0.]),mount=np.eye(4),
                base_zero=np.eye(4),rail_sign=1.,rail_bounds=[0.,.2])
        with patch.object(sys,'path',[str(B),*sys.path]):
            reach,_,summary=execution_reach_screen(station,NS(arm=arm),dict(robot_chains={},final_exits=[]),
                {},{'task':['r']},{'task':[[1.,0.,0.]]})
        self.assertTrue(reach['task','r']['short']['excluded'])
        self.assertFalse(reach['task','r']['long']['excluded'])
        self.assertEqual(summary['entire_pairs_excluded'],0)
        self.assertFalse(summary['geometric_verification'])

    def test_progress_serves_one_branch_and_releases_stalled_target(self):
        def attempt(tool,lo,hi):
            data=dict(source_u=[lo,hi],q7=[[0.],[1.]],geometry_checked_nodes_only=True,
                original_process_order_preserved=True,initial_anchor_connection_verified=False)
            return dict(robot_id='arm_1',tool_symbol=tool,failure=dict(partial_point_follow=data))
        logs=[dict(task_id='curve',attempts=[attempt('zero',0.,.6),attempt('tilt',.6,1.)])]
        best=partial_service(logs,'curve','arm_1')
        self.assertEqual(best['parameter_span'],.6)
        self.assertFalse(best['whole_route_verified'] or best['entry_connected'])
        self.assertIsNone(partial_service(logs,'curve','arm_2'))
        record=dict(task_id='curve',target_robot_id='arm_1',partial_service=best)
        first=select_execution_expansions(*fixture(),attempts=[record])[0]
        self.assertEqual(first['target_robot_id'],'arm_1')
        second=select_execution_expansions(*fixture(),attempts=[record,record])[0]
        self.assertNotEqual(second['target_robot_id'],'arm_1')

    def test_all_joint_counts_and_translation_sign(self):
        rng=np.random.default_rng(7219)
        for n in (1,3,6,7):
            for sign in (-1,1):
                arm=NS(pivots=rng.normal(size=(n,3)),axes=rng.normal(size=(n,3)),
                    mount=np.eye(4),physical_tip=rng.normal(size=3),virtual_extension_m=.05,
                    spray_axis=np.array([0.,0.,1.]),base_zero=np.eye(4),rail_sign=sign,rail_bounds=(-.7,1.2))
                arm.base_zero[:3,3]=[1.,-2.,.6]
                arm.mount[:3,3]=[0.,.1,.2]
                model=rail_envelope(arm)
                for e in np.linspace(-.7,1.2,30):
                    p=arm.physical_tip+arm.virtual_extension_m*arm.spray_axis+arm.mount[:3,3]
                    for axis,c in reversed(list(zip(arm.axes,arm.pivots))):
                        u=axis/np.linalg.norm(axis);a=rng.normal();v=p-c
                        p=c+v*np.cos(a)+np.cross(u,v)*np.sin(a)+u*(u@v)*(1-np.cos(a))
                    p+=arm.base_zero[:3,3]+np.array([sign*e,0.,0.])
                    check=point_rail_windows(model,[p],tolerance_m=0.)
                    self.assertFalse(check['excluded'])
                    lo,hi=check['node_windows_m'][0]
                    self.assertLessEqual(lo,e+1e-10)
                    self.assertGreaterEqual(hi,e-1e-10)

    def test_no_fixed_pose_but_mobile_bead_possible(self):
        model=dict(bounds_m=[-1.,1.],axis=[-1.,0.,0.],anchor_m=[.3,0.,0.],radius_m=.1)
        trial=point_rail_windows(model,[[1.3,0.,0.],[-.7,0.,0.]],tolerance_m=0.)
        self.assertFalse(trial['excluded'])
        self.assertIsNone(trial['common_e1_m'])
        self.assertAlmostEqual(trial['travel_lower_bound_m'],1.8)
        self.assertTrue(point_rail_windows(model,[[1.402,0.,0.]],tolerance_m=.0015)['excluded'])
        self.assertFalse(point_rail_windows(model,[[1.401,0.,0.]],tolerance_m=.0015)['excluded'])

    def test_only_shared_gun_off_state_removable(self):
        def path(a,b):
            return dict(q7=[[a,0],[b,0]],time_s=[0.,2.],tool_symbol='zero',glue_on=[False,False])
        shared=path(1,2)
        c=dict(robot_chains={'arm':[dict(task_id='u',process=dict(time_s=[0.,5.]),
            incoming_air_path=path(0,1))]},final_exits=[dict(robot_id='arm',path=shared)])
        self.assertEqual(removable_excursions(c,{})['u']['donor_motion_s'],5.)
        self.assertFalse(removable_excursions(c,dict(air_node_waits_s={'arm':{'exit:arm':{'1':.5}}})))
        shared['tool_symbol']='tilted'
        self.assertFalse(removable_excursions(c,{}))
        shared['tool_symbol']='zero';shared['glue_on'][1]=True
        self.assertFalse(removable_excursions(c,{}))

    def test_selectable_nozzle_independent_exclusion(self):
        args=list(fixture())
        args[4]['curve']=['arm_1']
        screen={('curve','arm_1'):{'one':dict(excluded=True)}}
        self.assertFalse(select_execution_expansions(*args,reach=screen))
        screen['curve','arm_1']['two']=dict(excluded=False,radius_m=2.,reach_margin_m=.5)
        opt,=select_execution_expansions(*args,reach=screen)
        self.assertAlmostEqual(opt['relative_reach_reserve'],.25)
        self.assertFalse(opt['accepted'])

    def test_box_mask_keeps_threshold_ties_and_original_order(self):
        def group(coords):
            v=np.array([[x,0.,0.]for x in coords])
            return NS(parts=[NS(pos=x) for x in coords]),(v,v)
        a,av=group([0.,1.2])
        b,bv=group([.05,.050001,.050002,1.2,1.2])
        selfref=NS(geometry=NS(cap_m=.05),module=NS(NUMERICAL_GUARD_M=.000001,
            _lower_gap=lambda x,y:abs(x.pos-y.pos)))
        rows=CurrentPairGeometry._pair_queue(selfref,a,b,av,bv)
        self.assertEqual([r[1].pos for r in rows],[0.,0.,1.2,1.2])
        self.assertEqual([r[2].pos for r in rows],[.05,.050001,1.2,1.2])

