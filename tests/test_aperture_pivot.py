"""Station independent aperture and budget tests."""
from pathlib import Path
import unittest
import sys
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import glueplan
B = Path(glueplan.__file__).parent / "_engine/workspace/abb_planner_release/backend"
with patch.object(sys,"path",[str(B),*sys.path]):
    from aperture_pivot import pivot_paths, verify_pivot, repeated_opening_contacts, outlet_chord
    from aperture_pivot import _sweep, _band, clearance_turn, _BudgetSpent


class NearEndTests(unittest.TestCase):
    def test_reuse_only_the_turn_for_an_unchanged_model_and_endpoints(self):
        arm,s,e,_=fixture(-1.,2.,.04)
        arm.mount=np.eye(4)
        e[0]=0.
        path=dict(q7=[s.tolist(),e.tolist(),e.tolist(),s.tolist()],
                  gate=dict(width=.2),proposed_sweep_m=.1)
        cache={}
        body=object()
        def profile(arm,body,start,end,budget,lead):
            return np.linspace(start,end,9),np.linspace(start,end,10),1.,2.
        def run(lead=False,saved=cache):
            return clearance_turn(arm,path,body,lambda:True,lead=lead,bands=saved)
        with patch('aperture_pivot._turn_profile',side_effect=profile) as compute:
            first=run()
            first['q7'][2][1]=123.
            path['q7'][2][0]=.02
            path['gate']['width']=.4
            second=run()
            self.assertEqual(compute.call_count,1)
            self.assertNotEqual(second['q7'][2][1],123.)
            self.assertAlmostEqual(second['q7'][-2][0],.0208)
            self.assertEqual(run(saved={}),second)
            run(lead=True)
            arm.mount[1,3]+=.001
            run()
            arm.axis_bounds[0,1]+=.01
            run()
            arm.base_zero[0,3]+=.01
            run()
            path['q7'][1][2]+=1e-10
            run()
            self.assertEqual(compute.call_count,7)
            with self.assertRaises(_BudgetSpent):
                clearance_turn(arm,path,body,lambda:False,bands=cache)
            self.assertEqual(compute.call_count,7)

    def test_interrupted_profile_is_not_retained(self):
        arm,s,e,_=fixture(-1.,2.,.04)
        arm.mount=np.eye(4)
        cache={}
        with patch('aperture_pivot._turn_profile',side_effect=_BudgetSpent):
            with self.assertRaises(_BudgetSpent):
                clearance_turn(arm,dict(q7=[s,e]),object(),lambda:True,bands=cache)
        self.assertEqual(cache,{})

    def test_repeated_bend_rechecks_collision_and_discards_rejected_motion(self):
        inputs=fixture(-1.,4.,2.)
        inputs[0].mount=np.eye(4)
        path=next(pivot_paths(*inputs))
        body=object()
        seen=[]
        bands={}
        def check(first,last):
            seen.append(tuple(last))
            return dict(valid=False,witness=dict(pair=['LINK04','doors:3']))
        cb=SimpleNamespace(observe=lambda q:dict(valid=True),budget=lambda:True,
                           edge_check=check)
        def profile(arm,body,start,end,budget,lead):
            return np.linspace(start,end,9),np.linspace(start,end,10),1.,2.
        with patch('aperture_pivot._turn_profile',side_effect=profile) as solve:
            for i in range(2):
                seen.clear()
                with patch('aperture_pivot.pivot_paths',return_value=iter([path])):
                    result=verify_pivot(*inputs,cb,body=body,turn_bands=bands)
                self.assertEqual(result['status'],'exhausted')
                self.assertTrue(any(x.get('surface_turn') for x in result['trials']))
                if i==0:
                    first=list(seen)
                    self.assertGreaterEqual(len(first),3)
                else:
                    self.assertEqual(seen,first)
                self.assertEqual(solve.call_count,2)

    def test_plain_slide_blocked_inside_edge_rejects_before_prefix(self):
        start=[0.]*7
        path=dict(gate=dict(kind='folded_withdrawal'),folded_return=True,
                  coupled_pullback=False,withdrawal_steps=1,wrist_lift_steps=0,
                  q7=[start,[0.,.2]+[0.]*5,[1.73,.2]+[0.]*5,start])
        cb=SimpleNamespace(budget=lambda:True,observe=lambda q:dict(valid=q[0]!=1.73/4),
                           edge_check=lambda a,b:self.fail('unnecessary prefix check'))
        with patch('aperture_pivot.end_opening',return_value=dict(open_end=-1)),patch(
                'aperture_pivot.folded_withdrawals',side_effect=[[path],[]]),patch(
                'aperture_pivot.pivot_paths',return_value=[]),patch('aperture_pivot.rail_bows',return_value=[]):
            result=verify_pivot(SimpleNamespace(joint_count=6),start,start,[np.zeros((2,3))],cb,body=object())
        self.assertEqual(result['trials'][0]['blocked_slide_fraction'],.25)
        self.assertEqual(result['status'],'exhausted')

    def test_first_task_can_withdraw_to_park_without_a_process_anchor(self):
        arm=SimpleNamespace(joint_count=6)
        start=[.1]*7;park=[0.]*7
        path=dict(gate=dict(kind='folded_withdrawal'),folded_return=True,q7=[start,park])
        cb=SimpleNamespace(budget=lambda:True,edge_check=lambda a,b:dict(valid=True))
        with patch('aperture_pivot.end_opening',return_value=dict(open_end=-1)),patch(
                'aperture_pivot.folded_withdrawals',return_value=[path]):
            result=verify_pivot(arm,start,park,[np.zeros((2,3))],cb,body=object(),anchors=[])
        self.assertEqual(result['status'],'checked')
        self.assertEqual(result['trials'][0]['checked_edges'],1)

    def test_blocked_axial_retreat_can_join_the_pre_lift_pose_directly(self):
        arm=SimpleNamespace(joint_count=6,axis_bounds=np.tile([-1.,1.],(7,1)))
        start=[0.]*7;mid=[.02]*7;goal=[.1]*7
        cb=SimpleNamespace(observe=lambda q:dict(valid=q!=mid),budget=lambda:True,
            edge_check=lambda a,b:dict(valid=a==start and b==goal))
        with patch('aperture_pivot.withdrawal_prefixes',return_value=[[start,mid]]):
            result=verify_pivot(arm,start,goal,[],cb,exits=[goal])
        self.assertEqual(result['status'],'checked')
        self.assertEqual(result['trials'][-1]['q7'],[start,goal])
        self.assertEqual(result['trials'][-1]['checked_edges'],1)

    def test_linkage_direction_tracks_geometry_and_ignores_pair_switches(self):
        from aperture_pivot import linkage_tangent
        arm=SimpleNamespace(axis_bounds=np.tile([-2.,2.],(7,1)))
        for k in (1.4,-.8):
            def sample(q):
                return dict(limiting_self_parts=['a','b'],
                            self_lower_bound_m=.0008+.05*(k*q[2]+q[3]+.016))
            cb=SimpleNamespace(observe=sample,budget=lambda:True)
            normal=linkage_tangent(arm,np.zeros(7),cb)
            self.assertAlmostEqual(normal[0]/normal[1],k)
        cb.observe=lambda q:dict(sample(q),limiting_self_parts=['a','c'] if q[2]>0 else ['a','b'])
        np.testing.assert_equal(linkage_tangent(arm,np.zeros(7),cb),np.zeros(2))
        cb.budget=lambda:False
        with self.assertRaises(_BudgetSpent):
            linkage_tangent(arm,np.zeros(7),cb)

    def test_rail_probe_rejects_interior_hit_but_never_certifies_motion(self):
        arm=SimpleNamespace(joint_count=6)
        start=[0.]*7
        path=dict(gate=dict(kind='folded_withdrawal'),folded_return=True,
                  coupled_pullback=True,withdrawal_steps=1,wrist_lift_steps=1,
                  q7=[start,[0.,.1]+[0.]*5,[0.,.2]+[0.]*5,[.5,.2]+[0.]*5,start])
        for status,answer,edge_count in [('blocked','exhausted',0),('budget_pending','pending',0),('clear','checked',4)]:
            checked=[]
            def observe(q):
                if status!='clear' and .099<q[0]<.101:return dict(valid=False,reason=status)
                return dict(valid=True)
            cb=SimpleNamespace(budget=lambda:True,observe=observe,
                edge_check=lambda a,b:checked.append((a,b)) or dict(valid=True))
            with patch('aperture_pivot.end_opening',return_value=dict(open_end=-1)),patch(
                    'aperture_pivot.folded_withdrawals',side_effect=[[path],[]]),patch(
                    'aperture_pivot.pivot_paths',return_value=[]),patch('aperture_pivot.rail_bows',return_value=[]):
                result=verify_pivot(arm,start,start,[np.zeros((2,3))],cb,body=object())
            self.assertEqual(result['status'],answer)
            self.assertEqual(len(checked),edge_count)
            if status=='blocked':self.assertAlmostEqual(result['trials'][0]['blocked_slide_fraction'],.2)

    def test_early_lift_preserves_verified_prefix_and_applies_wrist_delta(self):
        from aperture_pivot import earlier_lifts
        prefix=[[i*.01,1.,2.,3.,4.,i*.01,0.] for i in range(9)]
        lift=prefix[-1].copy()
        lift[5]+=.15
        path=prefix+[lift]
        candidates=list(earlier_lifts(path))
        self.assertEqual([len(c) for c in candidates],[10,8,6])
        for candidate in candidates:
            self.assertEqual(candidate[:-1],prefix[:len(candidate)-1])
            np.testing.assert_allclose(np.subtract(*candidate[-1:-3:-1]),[0,0,0,0,0,.15,0])

    def test_coupled_pullback_uses_last_clear_pose_and_respects_budget(self):
        from aperture_pivot import coupled_withdrawals
        arm=SimpleNamespace(axis_bounds=np.tile([-2.,2.],(7,1)),
            process_point=lambda q:(None,None,np.array([q[1],q[2],q[5]])))
        gate=dict(open_end=-1,side=-1,end_rail=.8)
        seen=[]
        def observe(q):
            if not q[0]:return dict(valid=True,self_lower_bound_m=.0012)
            seen.append(q)
            return dict(valid=len(seen)<4)
        cb=SimpleNamespace(observe=observe,budget=lambda:True)
        start=np.zeros(7)
        result=list(coupled_withdrawals(arm,start,gate,cb))
        self.assertEqual(len(seen),4)
        self.assertEqual(len(result),2)
        for path in result:
            self.assertEqual(path[:-1],[start.tolist(),*seen[:3]])
            self.assertGreater(path[-1][5],path[-2][5])
            self.assertGreater(path[1][0],0.)
            self.assertLess(path[1][2],0.)
        cb.observe=lambda q:dict(valid=False,reason='budget_pending')
        with self.assertRaises(_BudgetSpent):
            list(coupled_withdrawals(arm,start,gate,cb))

    def test_short_turn_probe_cannot_replace_dense_edges(self):
        base=[0.]*7;park=[1.]*7
        def option(rail):
            return dict(short_turn=True,gate={},q7=[base,[rail]+[0.]*6,[rail]+[.9]*6,park])
        def observe(q):
            return dict(valid=q[0]!=.25,pair=['LINK04','frame:0'],q7=q)
        def edge(a,b):
            return dict(valid=a[0]!=.5,witness=dict(pair=['NOZZLE_F2','frame:0']))
        cb=SimpleNamespace(observe=observe,edge_check=edge,budget=lambda:True)
        with patch('aperture_pivot.pivot_paths',return_value=[option(.25),option(.5),option(.75)]):
            result=verify_pivot(None,base,park,[],cb)
        self.assertEqual(result['status'],'checked')
        self.assertEqual([t['checked_edges'] for t in result['trials']],[0,1,3])
        self.assertEqual(result['trials'][0]['blocked_swivel_fraction'],.5)

    def test_obstruction_bends_only_the_rail_and_still_checks_every_edge(self):
        arm=SimpleNamespace(joint_count=6,axis_bounds=np.tile([-1.,1.],(7,1)))
        start=[.98]+[0.]*6;mid=[1.,.2]+[0.]*5;end=[.9]+[.4]*6
        def observe(q):
            return dict(valid=q[0]<.95,pair=['LINK04','frame:1'],q7=q)
        seen=[]
        def edge(a,b):
            seen.append((a,b))
            return dict(valid=True)
        cb=SimpleNamespace(observe=observe,budget=lambda:True,edge_check=edge)
        def solve():
            with patch('aperture_pivot.pivot_paths',return_value=[dict(gate={},q7=[start,mid,end])]):
                return verify_pivot(arm,start,end,[],cb,body=object())
        result=solve()
        self.assertEqual(result['status'],'checked')
        path=result['trials'][-1]['q7']
        self.assertEqual((path[0],path[-1]),(start,end))
        self.assertEqual(path[1][1:],mid[1:])
        self.assertTrue(-1.<=path[1][0]<.95)
        self.assertEqual(seen,list(zip(path,path[1:])))
        cb.edge_check=lambda a,b:dict(valid=False,witness={'pair':['LINK04','frame:1']})
        self.assertEqual(solve()['status'],'exhausted')
        cb.budget=lambda:False
        self.assertEqual(solve()['status'],'pending')
        arm.axis_bounds[0]=[1.,1.]
        self.assertEqual(solve()['status'],'exhausted')

    def test_rejoin_needs_same_connected_arm_and_physical_tool(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from paper_air_feedback import connected_withdrawals
        groups={'r':{'a':'tool','b':'tool','other':'long'}}
        graph=SimpleNamespace(component=lambda r,q:dict(contains_initial=q[0]>0))
        hints=[dict(robot_id=r,tool_symbol=t,q7=[x]*7)for r,t,x in
               [('r','b',1),('r','other',2),('r','a',-1),('s','b',3)]]
        self.assertEqual(connected_withdrawals(hints,'r','a',groups,graph),[[1]*7])

    def test_rejoin_proves_full_edge_and_honours_budget(self):
        arm=SimpleNamespace(joint_count=6,axis_bounds=np.tile([-1.,1.],(7,1)))
        start=[0.]*7;mid=[.02]*7;near=[.1]*7;far=[.5]*7
        calls=[]
        def edge(a,b):
            calls.append((a,b))
            return dict(valid=b!=near,witness=dict(pair=['LINK04','doors:1']))
        cb=SimpleNamespace(observe=lambda q:dict(valid=True),budget=lambda:True,edge_check=edge)
        with patch('aperture_pivot.withdrawal_prefixes',return_value=[[start,mid]]):
            rec=verify_pivot(arm,start,far,[],cb,exits=[far,near])
            self.assertEqual(rec['status'],'checked')
            self.assertEqual(calls,[(start,mid),(mid,near),(start,mid),(mid,far)])
            cb.observe=lambda q:dict(valid=False,reason='budget_pending')
            self.assertEqual(verify_pivot(arm,start,far,[],cb,exits=[near])['status'],'pending')
            self.assertEqual(len(calls),4)

    def test_short_turn_and_fallback_are_independent_for_either_rail_sign(self):
        from aperture_pivot import fold_return_options
        for sign in (1.,-1.):
            rail,stop=1.5*sign,2.*sign
            nodes=np.column_stack([[0.,rail,rail,stop,stop,0.],np.arange(6.)])
            choices=list(fold_return_options(nodes,rail,stop,0.))
            (a,short),(b,full)=choices[0],choices[-1]
            self.assertEqual([x*sign for x,_ in choices],[1.5,1.75,1.875,1.9375,2.])
            for location,q in choices:
                self.assertTrue(all(z[0]==location for z in q[-3:-1]))
            self.assertEqual((a,b),(rail,stop))
            np.testing.assert_equal(full,nodes.tolist())
            np.testing.assert_array_equal(np.asarray(short)[:,1],nodes[:,1])
            self.assertEqual((short[0],short[-1]),(full[0],full[-1]))
            self.assertEqual(sum(abs(np.diff(np.asarray(short)[:,0]))),3.)
            self.assertEqual(len(list(fold_return_options(nodes,stop,stop,0.))),1)

    def test_opening_detected_even_when_elbow_is_not_at_end(self):
        from aperture_pivot import folded_withdrawals
        bounds=np.tile([-2.,2.],(7,1))
        bounds[0]=[-3.,3.]
        arm=SimpleNamespace(joint_count=6,rail_sign=-1.,axis_bounds=bounds,
            pivots=np.zeros((6,3)),base_zero=np.eye(4),transforms=lambda q:[np.eye(4)]*7)
        start=np.zeros(7);start[1]=-1.
        vertices=[np.array([[-2.,-1.,0.],[2.,1.,1.]])]
        with patch('aperture_pivot.end_opening',return_value=dict(open_end=-1,end_rail=2.2)),patch(
                'aperture_pivot.withdrawal_prefixes',return_value=[[start.tolist(),(start+.01).tolist()]]):
            choices=list(folded_withdrawals(arm,start,np.zeros(7),vertices,lambda:True))
        self.assertTrue(choices)
        self.assertEqual(choices[0]['gate']['open_end'],-1)
        self.assertEqual(choices[-1]['turn_rail_m'],3.)
        import json
        self.assertEqual(json.loads(json.dumps(choices,allow_nan=False)),choices)
        self.assertTrue(any(p['short_turn'] for p in choices))
        self.assertFalse(choices[-1]['short_turn'])

    def test_return_uses_registered_rail_and_keeps_park(self):
        from aperture_pivot import folded_withdrawals
        start=np.zeros(7);start[1]=1.4
        park=np.array([0.,-1.4,-.3,.5,0.,.6,0.])
        vertices=[np.array([[-2.,-1.,0.],[2.,1.,1.]])]
        bounds=np.tile([-2.,2.],(7,1))
        arm=SimpleNamespace(joint_count=6,rail_sign=-1.,axis_bounds=bounds,
            pivots=np.zeros((6,3)),base_zero=np.eye(4),transforms=lambda q:[np.eye(4)]*7)
        arm.pivots[3,0]=1.7
        prefix=[start.tolist(),(start+.01).tolist()]
        with patch('aperture_pivot.end_opening',return_value=None),patch(
                'aperture_pivot.withdrawal_prefixes',return_value=[prefix]):
            self.assertFalse(list(folded_withdrawals(arm,start,park,vertices,lambda:True)))
            bounds[0,0]=-2.4
            proposal=next(folded_withdrawals(arm,start,park,vertices,lambda:True))
            nodes=np.asarray(proposal['q7'])
            np.testing.assert_array_equal(nodes[[0,-1]],[start,park])
            self.assertEqual(nodes[-2,0],-2.4)
            self.assertEqual(nodes[-2,1],park[1])
            self.assertTrue(np.all((nodes>=bounds[:,0])&(nodes<=bounds[:,1])))
            self.assertTrue(np.all(np.any(np.diff(nodes,axis=0)!=0,axis=1)))

    def test_same_route_priority_preserves_fairness_and_coverage(self):
        with patch.object(sys,"path",[str(B),*sys.path]):
            from paper_air_feedback import prefer_finishing_mode
        first=(4,4,-1,'a',dict(mode_id='a',task_id='task'))
        def choose(visits=5,gain=1,task='task'):
            other=(visits,visits,-gain,'b',dict(mode_id='b',task_id=task))
            return prefer_finishing_mode([first,other],first,'b')[3]
        self.assertEqual(choose(),'b')
        self.assertEqual(choose(visits=6),'a')
        self.assertEqual(choose(gain=0),'a')
        self.assertEqual(choose(task='unrelated'),'a')
        self.assertEqual(prefer_finishing_mode([first],first,'missing'),first)

    def test_long_bridge_cannot_starve_last_two_opening_edges(self):
        from aperture_pivot import opening_visit,next_opening_visit
        aperture=dict(status='pending',trials=[dict(checked_edges=27,q7=[None]*30)])
        bridge=dict(status='pending',method='contact_bridge')
        turn=None
        cursor=None
        for service,expected in enumerate([False,False,True,False,True,False],4):
            active=opening_visit(service,turn,cursor)
            self.assertEqual(active,expected)
            if active:cursor={'next':service}
            turn=next_opening_visit(service,turn,bridge if active else aperture)
        self.assertIsNone(next_opening_visit(10,turn,dict(aperture,status='checked')))
        self.assertTrue(opening_visit(10,None,cursor))
        self.assertTrue(opening_visit(5,None,None))

    def test_unfinished_contact_bridge_shares_turns_with_window(self):
        from aperture_pivot import opening_visit,next_opening_visit
        bridge=dict(status='pending',method='contact_bridge',trials=[dict(checked_edges=0)])
        aperture=dict(status='pending',trials=[dict(checked_edges=22,q7=[None]*30)])
        cursor=turn=None
        actions=[]
        for service in range(5,14):
            active=opening_visit(service,turn,cursor)
            if active:cursor={'next':service}
            actions.append(active)
            turn=next_opening_visit(service,turn,bridge if active else aperture)
        self.assertEqual(actions,[True,True,False]*3)
        self.assertIsNone(next_opening_visit(6,None,dict(bridge,trials=[dict(checked_edges=1)])))
        self.assertIsNone(next_opening_visit(6,None,dict(bridge,status='checked')))
        self.assertFalse(opening_visit(8,'near_end',cursor))

    def test_credit_only_for_pending_last_edges(self):
        from aperture_pivot import near_end
        for checked,expected in [(0,False),(26,False),(27,True),(28,True),(29,False)]:
            row=dict(status="pending",trials=[dict(checked_edges=checked,q7=[None]*30)])
            self.assertEqual(near_end(row),expected)
            self.assertFalse(near_end(dict(row,status="exhausted")))
            self.assertFalse(near_end(dict(row,method="contact_bridge")))
        self.assertFalse(near_end(None))
        self.assertFalse(near_end(dict(status="pending",trials=[])))


def fixture(side, x, travel):
    tf=np.eye(4)
    tf[:3,3]=[x,side*1.7,0]
    frame=np.array([[x-.4,side*.84,1.],[x+.4,side*.84,1.],[x,-side*.84,1.]])
    joints=np.zeros((6,3))
    joints[3:5,1]=[-.7*side,-1.8*side]
    joints[3:5,2]=1.
    arm=SimpleNamespace(joint_count=6,rail_sign=1.,base_zero=tf,pivots=joints,
        axes=[[0,0,1],[0,1,0],[0,1,0],[1,0,0],[0,1,0],[1,0,0]],
        transforms=lambda q:[tf]*7,
        process_point=lambda q:(np.array([x,-.65*side,1.]),None,np.array([x,-.60*side,1.])),
        axis_bounds=np.array([[-travel,travel]]+[[-3.2,3.2]]*6))
    return arm,np.zeros(7),np.ones(7)*.1,[frame]


class PivotTests(unittest.TestCase):
    def test_folded_turn_never_bypasses_edge_checks(self):
        arm,start,park,vertices=fixture(-1.,2.,1.)
        nodes=[start.tolist(),[.2]*7,[.3]*7,[.4]*7,[-3.1]*7,park.tolist()]
        path=dict(gate=dict(open_end=1),delayed_wrist=True,q7=nodes)
        alternate=dict(path,folded_return=True)
        cb=SimpleNamespace(observe=lambda q:dict(valid=True),budget=lambda:True,
                           edge_check=lambda a,b:dict(valid=False,witness=dict(pair=['LINK04','doors:3'])))
        with patch('aperture_pivot.pivot_paths',return_value=[path]), \
             patch('aperture_pivot.folded_end_turn',return_value=alternate) as folded:
            result=verify_pivot(arm,start,park,vertices,cb,body=object())
        folded.assert_called_once()
        self.assertTrue(result['trials'][0]['folded_return'])
        self.assertEqual(result['status'],'exhausted')
        self.assertEqual(result['trials'][0]['failed_edge'],0)

    def test_outward_turn_obeys_limits_and_chooses_shorter_travel(self):
        from aperture_pivot import outward_yaw
        limit=np.deg2rad(165.)
        for sign in (-1,1):
            self.assertAlmostEqual(outward_yaw([-1.,0.],sign*1.5,-limit,limit),sign*limit)
            self.assertAlmostEqual(outward_yaw([-1.,0.],sign*1.5,-3.3,3.3),sign*np.pi)
        self.assertIsNone(outward_yaw([-1.,0.],0.,-.4,.4))
        self.assertEqual(outward_yaw([1.,0.],-1.,-limit,limit),0.)

    def test_end_gate_with_limited_first_joint_still_proposes_exit(self):
        from aperture_pivot import longitudinal_withdrawal
        arm,start,park,vertices=fixture(-1.,2.,1.)
        arm.base_zero[:2,:2]=-np.eye(2)
        arm.axis_bounds[1]=[-2.88,2.88]
        start[1]=-1.5
        with patch('aperture_pivot.end_opening',return_value=dict(open_end=1,end_rail=-.5,side=-1)):
            choices=list(longitudinal_withdrawal(arm,start,park,vertices))
        self.assertTrue(choices)
        for choice in choices:
            q=np.asarray(choice['q7'])
            np.testing.assert_array_equal(q[[0,-1]],[start,park])
            self.assertEqual(q[-2,1],-2.88)
            self.assertTrue(np.all((q>=arm.axis_bounds[:,0])&(q<=arm.axis_bounds[:,1])))

    def test_withdrawal_waits_for_complete_connection(self):
        from aperture_pivot import withdrawal_prefixes
        q=np.zeros(7)
        arm=SimpleNamespace(joint_count=6,axis_bounds=np.tile([-1.,1.],(7,1)),
            tool=lambda x:np.eye(4),process_point=lambda x:(None,[1.,0.,0.],x[:3]))
        arm.axis_bounds[6]=0
        paths=list(withdrawal_prefixes(arm,q,lambda:True))
        self.assertEqual(len(paths),5)
        self.assertTrue(all(len(p)==13 and p[-1][6]==0 for p in paths))
        np.testing.assert_allclose(paths[0][-1][:3],[-.12,0,0],atol=.0005)
        goal=np.ones(7)*.25;goal[6]=0
        def chord(arm,x,anchors):
            return dict(q7=[list(x),goal.tolist()])
        def edge(a,b):
            if b==goal.tolist():
                return dict(valid=False,witness=dict(pair=['LINK04','doors:1']))
            return dict(valid=True)
        cb=SimpleNamespace(budget=lambda:True,observe=lambda x:dict(valid=True),edge_check=edge)
        with patch('aperture_pivot.outlet_chord',chord):
            result=verify_pivot(arm,q,goal,[],cb,body=object(),anchors=[('anchor',goal)])
            self.assertEqual(result['status'],'exhausted')
            self.assertEqual(result['trials'][-1]['checked_edges'],12)
            cb.budget=lambda:False
            self.assertEqual(verify_pivot(arm,q,goal,[],cb,body=object(),anchors=[('anchor',goal)])['status'],'pending')

    def test_outlet_chord_follows_physical_port_and_requires_edge_proofs(self):
        arm,start,end,vertices=fixture(-1.,2.,1.)
        def outlet(q):
            xyz=np.array([q[0]+q[1]**2,q[2],q[3]])
            return xyz+[.05,0.,0.],None,xyz
        arm.process_point=outlet
        end[1]=.45
        anchors=[('far',end*1.2),('near',end)]
        proposal=outlet_chord(arm,start,anchors)
        self.assertEqual(proposal['gate']['anchor_mode_id'],'near')
        q=np.array(proposal['q7'])
        np.testing.assert_array_equal(q[[0,-1]],[start,end])
        np.testing.assert_allclose([outlet(x)[2]for x in q],np.linspace(outlet(start)[2],outlet(end)[2],len(q)),atol=1e-8)
        checked=[]
        def edge(a,b):
            checked.append((a,b))
            return dict(valid=len(checked)!=2,reason='budget_pending')
        cb=SimpleNamespace(observe=lambda x:dict(valid=True),edge_check=edge)
        result=verify_pivot(arm,start,end,vertices,cb,anchors=anchors)
        self.assertEqual(result['status'],'pending')
        self.assertEqual(result['trials'][0]['checked_edges'],1)
        cb.edge_check=lambda a,b:dict(valid=True)
        result=verify_pivot(arm,start,end,vertices,cb,anchors=anchors)
        self.assertEqual(result['status'],'checked')
        self.assertEqual(result['trials'][0]['checked_edges'],len(q)-1)
        arm.axis_bounds[0,1]=.101
        self.assertIsNone(outlet_chord(arm,start,anchors))
        self.assertIsNone(outlet_chord(arm,start,[]))

    def test_pivot_reuses_graph_and_next_expansion_preserves_history(self):
        import hashlib, json, tempfile
        with patch.object(sys,"path",[str(B),*sys.path]):
            from paper_air_feedback import save_search_result,load_checkpoint,current_records
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            checkpoint=root/'live.jsonl.gz'
            from paper_air_feedback import read_connector_summary,save_checkpoint
            proof=dict(binding=dict(profile_id='p',physical_scene='s',robot_id='r',tool_symbol='t',
                                    source_q7=[0]*7,target_q7=[1]*7),
                       search_state=dict(active=False,open_ids=[],seed_index=0),
                       kernel_request=dict(seed_frontiers=[]),
                       initial_side_search_state=dict(active=False),initial_side_request=dict(seed_frontiers=[]))
            for active in [True,False]:
                proof['initial_side_search_state']['active']=active
                save_checkpoint(checkpoint,proof)
                self.assertEqual(read_connector_summary(checkpoint),
                                 dict(binding=proof['binding'],pending=active,exhausted=not active))
                self.assertEqual(load_checkpoint(checkpoint),proof)
            rows=[dict(robot_id=r,tool_symbol=t,observation_id=i,q7=[0]*7,status=s,pair=['a','b'],body_shift_m=0)
                  for i,(r,t,s) in enumerate([('R1','a','complete'),('R1','a','pending'),
                                              ('R1','b','complete'),('R2','a','complete')],1)]
            records=root/'observations.jsonl'
            records.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            for diagnostic,index in ((True,0),(False,1)):
                pool,last=current_records(records,'R1','a',diagnostic)
                self.assertEqual(last,4)
                self.assertEqual(list(pool.values()),[rows[index]])
            self.assertEqual(current_records(records,'R2','a')[1],4)
            with records.open('a',encoding='utf8')as f:
                f.write(json.dumps(dict(rows[0],observation_id=9))+'\n')
            for _ in range(2):
                pool,last=current_records(records,'R1','a')
                self.assertEqual((next(iter(pool.values()))['observation_id'],last),(9,9))
            records.write_bytes(records.read_bytes().replace(b'R1',b'R3'))
            self.assertEqual(current_records(records,'R1','a'),({},9))
            self.assertTrue(current_records(records,'R3','a')[0])
            state={'nodes':[1]}
            def step(name,method,status=None):
                folder=root/name
                folder.mkdir()
                driver=dict(method=method,resume_checkpoint=state,pivot={'status':status})
                save_search_result(folder,checkpoint,driver)
                self.assertIs(driver['resume_checkpoint'],state)
                data=json.loads((folder/'search_result.json').read_bytes())
                self.assertNotIn('resume_checkpoint',data)
                self.assertEqual(data['pivot']['status'],status)
                info=data['resume_checkpoint_reference']
                saved=folder/info['file']
                self.assertTrue(saved.samefile(checkpoint))
                self.assertEqual(info['sha256'],hashlib.sha256(saved.read_bytes()).hexdigest())
                self.assertEqual(info['bytes'],saved.stat().st_size)
                return saved
            first=step('a','expand')
            for status in ('pending','checked'):
                self.assertTrue(step(status,'aperture_pivot',status).samefile(first))
            state['nodes'].append(2)
            second=step('b','expand')
            self.assertFalse(second.samefile(first))
            self.assertEqual(load_checkpoint(first),{'nodes':[1]})
            self.assertEqual(load_checkpoint(second),state)

    def test_surface_sweep_rail_sign_and_revolute_derivative(self):
        arm,_,_,_=fixture(-1.,2.,1.)
        arm.rail_sign=-1.
        q=np.array([[.32,.28,.04,-.12,.25,.15,.11]])
        points={6:np.array([[.1,.32,.9]])}
        chunks,axes,pivots=_sweep(arm,points,q)
        pt=chunks[0][1][0,0]
        for j in range(7):
            d=np.eye(7)[j]*1e-6
            actual=(_sweep(arm,points,q+d)[0][0][1][0,0]-_sweep(arm,points,q-d)[0][0][1][0,0])/(2e-6)
            expected=np.array([-1.,0.,0.])if j==0 else np.cross(axes[0,j-1],pt-pivots[0,j-1])
            np.testing.assert_allclose(actual,expected,atol=1e-8)

    def test_surface_band_clamps_rail_and_preserves_endpoints(self):
        from scipy.spatial import cKDTree
        arm,s,e,_=fixture(-1.,2.,1.)
        arm.axis_bounds[0]=[0.,.1]
        group={6:np.array([[.12,.32,.9]])}
        mid=_sweep(arm,group,((s+e)/2)[None])[0][0][1][0,0]
        tree=cKDTree([mid+[.002,0.,0.]])
        for refine in (True,False):
            q,_=_band(arm,group,tree,s,e,refine=refine,budget=lambda:True)
            np.testing.assert_array_equal(q[[0,-1]],[s,e])
            self.assertTrue((q>=arm.axis_bounds[:,0]).all() and (q<=arm.axis_bounds[:,1]).all())
            self.assertRaises(_BudgetSpent,_band,arm,group,tree,s,e,refine=refine,budget=lambda:False)

    def test_forearm_contact_uses_joint_surface_turn_without_outlet_retraction(self):
        inputs=fixture(-1.,4.,2.)
        path=next(pivot_paths(*inputs))
        for pair,expected in [(['LINK04','doors:3'],True),(['LINK04','frame:2'],True),
                              (['LINK04','LINK01'],False),(['LINK02','frame:2'],False)]:
            cb=SimpleNamespace(observe=lambda q:dict(valid=True),budget=lambda:True,
                edge_check=lambda a,b:dict(valid=False,witness=dict(pair=pair)))
            with patch('aperture_pivot.pivot_paths',return_value=iter([path])), \
                    patch('aperture_pivot.retract_before_turn') as retract, \
                    patch('aperture_pivot.clearance_turn',return_value=dict(path,surface_turn=True)) as turn:
                result=verify_pivot(*inputs,cb,body=object())
            retract.assert_not_called()
            self.assertEqual(turn.called,expected)
            self.assertEqual(result['status'],'exhausted')
            if expected:
                self.assertEqual(turn.call_args.args[1]['turn_trigger'],'LINK04')
                self.assertEqual(result['trials'][-1]['failed_edge'],0)

    def test_modified_turn_must_pass_ordinary_edge_check(self):
        inputs=fixture(-1.,4.,2.)
        path=next(pivot_paths(*inputs))
        alternate=dict(path,surface_turn=True)
        cb=SimpleNamespace(observe=lambda q:dict(valid=True),budget=lambda:True,
            edge_check=lambda a,b:dict(valid=False,witness=dict(pair=['NOZZLE_A','frame:1'])))
        with patch('aperture_pivot.pivot_paths',return_value=iter([path])), \
                patch('aperture_pivot.retract_before_turn',return_value=()), \
                patch('aperture_pivot.clearance_turn',return_value=alternate):
            result=verify_pivot(*inputs,cb,body=object())
        self.assertEqual(result['status'],'exhausted')
        self.assertTrue(result['trials'][-1]['surface_turn'])
        self.assertEqual(result['trials'][-1]['checked_edges'],0)
        self.assertEqual(len(result['trials']),3)

    def test_lead_reverses_with_the_arc_and_stays_on_assigned_track(self):
        arm,s,e,_=fixture(-1.,2.,.04)
        arm.mount=np.eye(4)
        mesh=(np.array([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.]]),np.array([[0,1,2]]))
        body=SimpleNamespace(parts=[SimpleNamespace(mesh=mesh)]*7)
        for direction in (1.,-1.):
            e[0]=0.
            last=e.copy();last[0]=direction*.035
            path=dict(q7=[s.tolist(),e.tolist(),last.tolist(),s.tolist()],
                      gate=dict(width=1.),proposed_sweep_m=.1)
            def linear(arm,parts,tree,x,y,refine,**kw):
                return np.linspace(x,y,10 if refine else 9),0.
            with patch('aperture_pivot._body_tree',return_value=object()),patch('aperture_pivot._band',side_effect=linear):
                proposal=clearance_turn(arm,path,body,lambda:True,lead=True)
            nodes=np.array(proposal['q7'])
            self.assertAlmostEqual(proposal['rail_lead_peak_m'],.04)
            self.assertEqual(np.sign(nodes[2,0]),direction)
            self.assertTrue(np.all(abs(nodes[:,0])<=.04))
            np.testing.assert_array_equal(nodes[0],s)
            np.testing.assert_array_equal(nodes[-1],s)
            self.assertEqual(nodes[7,0],0.)
            self.assertEqual(path['q7'][2][0],direction*.035)

    def test_nozzle_sweep_retracts_then_rechecks_both_edges(self):
        arm,start,park,_=fixture(-1.,4.,2.)
        arm.axis_bounds[0]=[0.,0.]
        arm.tool=lambda q:np.eye(4)
        arm.process_point=lambda q:(None,np.array([0.,0.,-1.]),
            np.array([q[1],0.,q[2]-.4*q[1]*(1.-q[1])]))
        level=start.copy();level[1]=1.
        path=dict(q7=[start.tolist(),level.tolist(),park.tolist()])
        for interrupted in (True,False):
            edges=[]
            def check(x,y):
                edges.append((x,y))
                if len(edges)==1:return dict(valid=False,witness=dict(pair=['NOZZLE_A','panel:3']))
                if len(edges)==3 and interrupted:return dict(valid=False,reason='budget_pending')
                return dict(valid=True)
            with patch('aperture_pivot.pivot_paths',return_value=iter([path])):
                r=verify_pivot(arm,start,park,[],SimpleNamespace(observe=lambda q:dict(valid=True),edge_check=check))
            self.assertEqual(r['status'],'pending' if interrupted else 'checked')
            self.assertEqual(r['trials'][1]['checked_edges'],1 if interrupted else 3)
            self.assertEqual(edges[1][0],start.tolist())
            self.assertEqual(edges[1][1],edges[2][0])
            self.assertEqual(edges[2][1],level.tolist())
            self.assertEqual(edges[1][1][0],0.)
            self.assertGreater(edges[1][1][2],.09)
            self.assertEqual(path['q7'],[start.tolist(),level.tolist(),park.tolist()])

    def test_oblique_entry_when_window_center_is_beyond_segment(self):
        import math
        for side in (-1.,1.):
            for rail_sign in (-1.,1.):
                arm,start,park,vertices=fixture(side,1.5,3.2)
                arm.rail_sign=rail_sign
                arm.axis_bounds[0]=[0.,3.2] if rail_sign>0 else [-3.2,0.]
                park[0]=rail_sign*1.4
                vertices[0][:,0]-=.31
                def process(q):
                    tip=np.array([1.5+rail_sign*q[0]+2*np.cos(q[1]),side*1.7+2*np.sin(q[1]),1.])
                    return tip,None,tip
                arm.process_point=process
                path=next(pivot_paths(arm,start,park,vertices))
                q=np.asarray(path['q7'])
                self.assertAlmostEqual(path['initial_yaw_offset_rad'],math.atan2(.31,path['depth_m']))
                self.assertEqual(q[1,0],0.)
                self.assertTrue(np.all(np.diff(rail_sign*q[1:-1,0])>=-1e-12))
                self.assertTrue(np.all(q>=arm.axis_bounds[:,0]))
                self.assertTrue(np.all(q<=arm.axis_bounds[:,1]))
                # Intersect the level arm ray with the opening plane.
                x=1.5+(path['gate']['y']-side*1.7)/np.tan(q[1,1])
                self.assertAlmostEqual(x,path['gate']['center_x'])

    def test_window_beyond_full_stroke_is_not_an_entry(self):
        arm,start,park,vertices=fixture(-1.,1.,.5)
        vertices[0][:,0]-=5.
        with patch('aperture_pivot.side_aperture',return_value=dict(
                center_x=-4.,side=-1.,y=-.84,width=.8,height_z=1.)):
            self.assertFalse(list(pivot_paths(arm,start,park,vertices)))

    def test_limited_yaw_unwinds_at_the_available_rail_end_on_both_sides(self):
        import json
        for side in (1., -1.):
            arm,start,park,body=fixture(side,.25,3.)
            arm.axis_bounds[1]=[-2.88,2.88]
            arm.axis_bounds[0]=[0.,3.]
            arm.base_zero[:3,:3]=np.diag([-1.,-1.,1.])
            arm.pivots[3:5,1]*=-1
            arm.rail_sign=-1.
            def process(q):
                tip=np.array([.25-q[0]-2.*np.cos(q[1]),side*1.7-2.*np.sin(q[1]),1.])
                return tip,None,tip
            arm.process_point=process
            path=next(pivot_paths(arm,start,park,body))
            self.assertTrue(path['rail_end_return'])
            json.dumps(path,allow_nan=False)
            nodes=np.asarray(path['q7'])
            np.testing.assert_array_equal(nodes[0],start)
            np.testing.assert_array_equal(nodes[-1],park)
            self.assertTrue(np.all(nodes>=arm.axis_bounds[:,0]))
            self.assertTrue(np.all(nodes<=arm.axis_bounds[:,1]))
            self.assertAlmostEqual(nodes[-3,1],side*2.88)
            self.assertAlmostEqual(nodes[-2,1],park[1])
            self.assertEqual(nodes[-2,0],arm.axis_bounds[0,1])
            self.assertGreater(side*process(nodes[-3])[2][1],.84)

    def test_too_little_yaw_leaves_tip_inside_so_no_partial_turn_is_accepted(self):
        arm,start,park,vertices=fixture(1.,.25,2.)
        arm.axis_bounds[1]=[-1.58,1.58]
        alternatives=list(pivot_paths(arm,start,park,vertices))
        self.assertTrue(alternatives)
        self.assertTrue(all(not path['rail_end_return'] and path['turn']==1 for path in alternatives))

    def test_pivot_failure_diagnostics_preserve_checkpoint_lineages(self):
        with patch.object(sys,"path",[str(B),str(B.parents[1]/'realistic_station_20261104'),*sys.path]):
            from paper_air_feedback import connection_witnesses
        from copy import deepcopy
        direct=dict(observation_id=1)
        action=dict(observation_id=2)
        trial=dict(observation_id=3)
        entries=[dict(seed_id='s',direct_to_initial_frontier=dict(witness=direct),
            actions=[dict(proof=dict(witness=action))])]
        state=dict(expansions=entries)
        driver=dict(expansions=entries,resume_checkpoint=dict(search_state=state),
                    pivot=dict(trials=[dict(failure=trial),dict(checked_edges=4)]))
        before=deepcopy(state)
        self.assertEqual(list(connection_witnesses(driver)),[direct,action,trial])
        self.assertEqual(state,before)
        self.assertEqual([e['seed_id'] for e in state['expansions']],['s'])

    def test_longitudinal_exit_follows_the_registered_rail_in_both_directions(self):
        for side,sign,rail_sign in [(1.,-1.,-1.),(-1.,1.,-1.),(-1.,-1.,1.)]:
            arm,first,park,body=fixture(side,2.,.6)
            arm.rail_sign=rail_sign
            arm.pivots[3:5,0]=sign*.7
            path=next(pivot_paths(arm,first,park,body))
            q=np.array(path['q7'])
            self.assertEqual(path['gate']['open_end'],sign)
            self.assertGreater((q[2,0]-q[1,0])*rail_sign*sign,0.)
            self.assertLessEqual(abs(q[:,0]).max(),.6)
            np.testing.assert_array_equal(q[0],first)
            np.testing.assert_array_equal(q[-1],park)

    def test_longitudinal_exit_requires_available_travel(self):
        arm,first,park,body=fixture(1.,0.,.6)
        arm.pivots[3:5,0]=-.7
        first[0]=-.6
        self.assertFalse(list(pivot_paths(arm,first,park,body)))

    def test_blocked_end_opening_never_qualifies(self):
        arm,first,park,body=fixture(1.,0.,.6)
        arm.pivots[3:5,0]=-.7
        cb=SimpleNamespace(observe=lambda q:dict(valid=True),
            edge_check=lambda a,b:dict(valid=False,reason='body_or_self_clearance'))
        result=verify_pivot(arm,first,park,body,cb)
        self.assertEqual(result['status'],'exhausted')
        self.assertTrue(result['trials'])
        self.assertTrue(all(t['checked_edges']==0 for t in result['trials']))

    def test_mirrored_translated_cells_and_shorter_rails(self):
        for side,x,travel in [(-1.,5.,.7),(1.,-3.,1.2)]:
            arm,first,park,body=fixture(side,x,travel)
            route=next(pivot_paths(arm,first,park,body))
            q=np.array(route['q7'])
            np.testing.assert_array_equal(q[0],first)
            np.testing.assert_array_equal(q[-1],park)
            self.assertAlmostEqual(route['gate']['center_x'],x)
            self.assertLessEqual(abs(q[:,0]).max(),travel)
            self.assertAlmostEqual(q[1,1],-side*np.pi/2)

    def test_undetected_aperture_has_no_admission(self):
        arm,first,park,body=fixture(1.,3.,2.)
        body[0][1,0]=body[0][0,0]
        self.assertEqual(list(pivot_paths(arm,first,park,body)),[])

    def test_only_distinct_contacts_for_this_saved_search(self):
        def expansion(i,robot="arm"):
            return dict(direct_to_initial_frontier=dict(witness=dict(valid=False,robot_id=robot,
                pair=['LINK04','doors:2'],tool_symbol='tip',physical_scene='s',observation_id=i)))
        rows=[expansion(1),expansion(1),expansion(2,"other"),expansion(3)]
        check=dict(search_state=dict(expansions=rows))
        self.assertEqual(repeated_opening_contacts(check,'arm','tip','s'),2)
        self.assertEqual(repeated_opening_contacts(check,'arm','tip','other'),0)

    def test_nozzle_body_witnesses_exclude_self_contacts(self):
        def witness(i,part,obstacle):
            return dict(proof=dict(witness=dict(valid=False,robot_id='arm',pair=[part,obstacle],
                tool_symbol='tip',physical_scene='s',observation_id=i)))
        actions=[witness(1,'NOZZLE_A','doors:2'),witness(2,'NOZZLE_B','chassis:1'),
                 witness(3,'NOZZLE_A','LINK03'),witness(4,'LINK02','doors:2')]
        check=dict(initial_side_search_state=dict(expansions=[dict(actions=actions)]))
        self.assertEqual(repeated_opening_contacts(check,'arm','tip','s'),2)

    def test_phased_lift_does_not_cross_rail_or_replace_direct_option(self):
        for side in (-1.,1.):
            arm,first,park,body=fixture(side,0.,.6)
            arm.pivots[3:5,0]=-.7
            first[2]=1.
            first[5]=.9
            arm.process_point=lambda q:(None,None,[0.,-side*(4*q[2]*(1-q[2])+.9-q[5]),1.])
            options=list(pivot_paths(arm,first,park,body))
            self.assertTrue(options[0]['delayed_wrist'])
            q=np.array(options[0]['q7'])
            np.testing.assert_array_equal(q[0],first)
            np.testing.assert_array_equal(q[-1],park)
            self.assertAlmostEqual(q[1,0],first[0])
            self.assertGreater(q[1,5],.5)
            self.assertTrue(any(len(p['q7'])==5 for p in options))

    def test_dense_interference_and_interruption_do_not_qualify(self):
        for reason,expected in [('budget_pending','pending'),('body_or_self_clearance','exhausted')]:
            cb=SimpleNamespace(observe=lambda q:dict(valid=True),edge_check=lambda a,b:dict(valid=False,reason=reason))
            r=verify_pivot(*fixture(-1.,4.,1.),cb)
            self.assertEqual(r['status'],expected)
            self.assertTrue(all(t['checked_edges']==0 for t in r['trials']))

    def test_edges_span_both_exact_ends(self):
        inputs=fixture(-1.,4.,2.)
        edges=[]
        def visit(a,b):
            edges.append((a,b))
            return dict(valid=True)
        res=verify_pivot(*inputs,SimpleNamespace(observe=lambda q:dict(valid=True),edge_check=visit))
        self.assertEqual(res['status'],'checked')
        self.assertEqual(len(edges),res['trials'][0]['checked_edges'])
        self.assertEqual(edges[0][0],inputs[1].tolist())
        self.assertEqual(edges[-1][1],inputs[2].tolist())
        self.assertTrue(all(a[1]==b[0]for a,b in zip(edges,edges[1:])))

