import unittest
import numpy as np
from glueplan.joint_entry import joint_entry


class TestJointEntry(unittest.TestCase):
    def test_gate_search_borrows_only_half_the_budget_remaining_after_body_checks(self):
        from unittest.mock import patch
        from glueplan.frontiers import extend_air_frontiers
        home=[0.]*7
        path=dict(q7=[home,home],time_s=[0.,1.],
                  events=[dict(phase='hold',start=0.,end=1.)])
        mode=dict(self.modes[0],tool='outlet')
        # A neighbouring entry reaches the same point. Even if both body
        # proposals spent their entire share, the gate can still be tried.
        gate=('neighbour','peer',np.array([home,mode['process']['q7'][0]]))
        checks=[]
        def clear(q):
            checks.append(tuple(q))
            return .02
        with patch('glueplan.opening_sweep.body_sweep_entry',return_value=(None,400)), \
                patch('glueplan.joint_entry.folded_endpoint_entry',return_value=(None,200)), \
                patch('glueplan.joint_entry.extend_air_frontiers',wraps=extend_air_frontiers) as extend:
            result=joint_entry(path,[mode],arm=self,clearance=clear,weights=None,
                               budget=1200,gates=[gate],geometry=object())
        self.assertEqual(result['method'],'opposite_entry')
        self.assertTrue(result['joined'])
        self.assertEqual(result['calls'],600+len(checks))
        self.assertGreater(len(checks),0)
        self.assertEqual(extend.call_args.kwargs['budget'],300-len(checks))

    def test_shift_shoulder_out_of_narrow_contact_band(self):
        from glueplan.joint_entry import offset_shoulder_turn
        nodes=[[0.,0.,1.],[0.,1.,1.]]
        for sign in (-1,1):
            def observe(q):
                return dict(valid=not (.89<q[1]<.93 and sign*q[0]<.04))
            result=offset_shoulder_turn(nodes,0,(-.06,.06),observe)
            self.assertEqual(result,[nodes[0],[sign*.05,0.,1.],[sign*.05,1.,1.],nodes[1]])
            self.assertIsNone(offset_shoulder_turn(nodes,0,(-.03,.03),observe))
            def blocked(q):
                return dict(valid=observe(q)['valid'] and not (q[1]==1. and abs(q[0])>.02))
            self.assertIsNone(offset_shoulder_turn(nodes,0,(-.06,.06),blocked))

    def test_clearance_gated_lift_on_both_rail_directions(self):
        from glueplan.joint_entry import lift_path
        for travel in (-.6,1.2):
            nodes=[[0.,0.],[0.,1.],[travel,1.]]
            def observe(q):
                progress=q[0]/travel
                return dict(valid=0<=progress<=1 and not (.08<q[1]<.8 and progress<.12))
            changed,i=lift_path(nodes,1,observe)
            self.assertEqual(i,2)
            self.assertEqual(changed,[[0.,0.],[travel/8,0.],[travel/4,1.],[travel,1.]])
            self.assertEqual(nodes,[[0.,0.],[0.,1.],[travel,1.]])
            self.assertIsNone(lift_path(nodes,1,lambda q:dict(valid=False))[0])
            self.assertIs(lift_path(nodes,1,lambda q:dict(valid=True))[0],nodes)

    axis_bounds=np.tile([-1.,1.],(7,1))

    def point_and_jacobian(self,x):
        return x[:3],np.array([1.,0.,0.]),np.eye(3,7),np.zeros((3,7))

    def setUp(self):
        q=lambda x:[x,0.,0.,0.,0.,0.,0.]
        self.path=dict(q7=[q(.8),q(.2),q(.1),q(.1)],time_s=[0.,1.,2.,3.],
            events=[dict(phase='glue',start=0.,end=1.),dict(phase='air',start=1.,end=3.)])
        self.modes=[dict(task=k,robot='A',process=dict(source_u=[0.,1.],q7=[q(a),q(b)]))
                    for k,a,b in [('T',.8,.75),('U',.4,.11)]]

    def test_folded_endpoint_keeps_air_and_dispensing_separate(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from glueplan.route_recovery import recover_trip
        mode=dict(self.modes[0],tool='outlet')
        start,end=mode['process']['q7']
        park=[0.]*7
        via=[.5]+[0.]*6
        path=dict(q7=[park,park],time_s=[0.,8.],
                  events=[dict(phase='hold',start=0.,end=8.,tool=None,task=None)])
        geo=SimpleNamespace(ensure_body=lambda:None,full_geometry=SimpleNamespace(vehicle=[]),
            arm=lambda r,t:self,check_static=lambda r,t,q:dict(valid=True))
        def proposals(arm,q,home,*args,**kwargs):
            yield dict(q7=[q,via,home],withdrawal_steps=0,wrist_lift_steps=0,
                       short_turn=True,turn_rail_m=.2,gate=dict(end_rail=.2))
        module=SimpleNamespace(folded_withdrawals=proposals,_BudgetSpent=RuntimeError)
        with patch.dict(sys.modules,aperture_pivot=module):
            hit=joint_entry(path,[mode],arm=self,clearance=lambda q:.02,weights=None,
                            budget=512,geometry=geo)
        self.assertEqual(hit['bridge'],dict(index=0,via=[via],u=1.))
        def lifted(arm,q,home,*args,**kwargs):
            yield dict(q7=[q,via,home],withdrawal_steps=0,wrist_lift_steps=1,
                       short_turn=True,turn_rail_m=.2,gate=dict(end_rail=.2))
        blocked=SimpleNamespace(**vars(geo))
        blocked.check_static=lambda r,t,q:dict(valid=abs(q[0]-.625)>1.e-6)
        with patch.dict(sys.modules,aperture_pivot=SimpleNamespace(
                folded_withdrawals=lifted,_BudgetSpent=RuntimeError)):
            alternate=joint_entry(path,[mode],arm=self,clearance=lambda q:.02,weights=None,
                                  budget=512,geometry=blocked)
        self.assertEqual(alternate['bridge']['u'],0.)
        def turns(arm,q,home,*args,**kwargs):
            for rail in (.5,.9):
                fold=[rail,.8]+[0.]*5
                aligned=[rail,0.]+[0.]*5
                yield dict(q7=[q,[.5,0.,1.]+[0.]*4,[.5,.9,1.]+[0.]*4,fold,aligned,home],
                           withdrawal_steps=0,wrist_lift_steps=0,
                           turn_rail_m=rail,gate=dict(end_rail=.5))
        blocked.check_static=lambda r,t,q:dict(valid=not(q[0]<.7 and .3<q[1]<.5 and q[2]==0.))
        with patch.dict(sys.modules,aperture_pivot=SimpleNamespace(
                folded_withdrawals=turns,_BudgetSpent=RuntimeError)):
            farther=joint_entry(path,[mode],arm=self,clearance=lambda q:.02,weights=None,
                                budget=1024,geometry=blocked)
        # The local shift clears the band without travelling to the .9 fallback.
        self.assertEqual([q[0]for q in farther['bridge']['via']][:4],[.5,.7,.7,.5])
        self.assertTrue(all(blocked.check_static(None,None,q)['valid']
                            for q in farther['bridge']['via']))
        delayed=dict(q7=[park,park,via],time_s=[0.,8.,9.],events=[
            dict(phase='wait',start=0.,end=8.),dict(phase='air',start=8.,end=9.)])
        with patch.dict(sys.modules,aperture_pivot=module):
            later=joint_entry(delayed,[mode],arm=self,clearance=lambda q:.02,weights=None,
                              budget=512,geometry=geo)
        self.assertEqual((later['index'],later['bridge']['index']),(1,1))
        arm=SimpleNamespace(axis_bounds=self.axis_bounds,process_point=lambda x:(x[:3],))
        def recover(gap):
            return recover_trip('T',[start[:3],end[:3]],path,arm,dict(mode,bridges=[hit['bridge']]),
                gap,lambda a,b,on:.1,process_hint=mode['process'],anchors=0)
        trip=recover(lambda q:.02)['trip']
        self.assertEqual([e['phase'] for e in trip['events']],['air','glue','exit'])
        self.assertEqual(trip['q7'],[park,via,end,start,end,via,park])
        from glueplan.insertions import insert_trip
        self.assertEqual(insert_trip(path,trip,0),trip)
        scheduled=insert_trip(delayed,trip,later['index'],waits=[0],advance_s=trip['time_s'][-1])
        self.assertEqual(scheduled['time_s'][-1],9.)
        self.assertEqual(scheduled['events'][-1]['start'],8.)
        self.assertEqual(path['events'][0]['phase'],'hold')
        for update in (dict(task='reserved'),dict(phase='wait'),dict(tool='locked')):
            protected=dict(path,events=[dict(path['events'][0],**update)])
            with self.assertRaises(ValueError):
                insert_trip(protected,trip,0)
        self.assertEqual(recover(lambda q:0. if .215<q[0]<.23 else .02)['stage'],'connection')

    def test_close_root_grouping_never_crosses_robot(self):
        from glueplan.joint_entry import entry_groups
        a,b=self.modes
        self.assertEqual(len(entry_groups([dict(a,tool='0'),dict(a,tool='45')])),2)
        groups=entry_groups([a,b,dict(a,task='V'),dict(a,robot='B')],radius=.1)
        self.assertEqual([len(g) for g in groups],[2,1,1])
        self.assertEqual({m['task'] for m in groups[0]},{'T','V'})

    def test_opening_keeps_original_air_index(self):
        hit=joint_entry(self.path,[dict(self.modes[1],method='opening')],
                        arm=self,clearance=lambda q:.02,weights=None,budget=15)
        self.assertTrue(hit['joined'])
        self.assertIn(hit['bridge']['index'],[2,3])
        self.assertEqual(hit['bridge']['u'],1.)

    def test_roots_and_valve_closed(self):
        hit=joint_entry(self.path,self.modes,arm=self,clearance=lambda q:.02,weights=None,budget=15)
        self.assertTrue(hit['joined'])
        self.assertEqual(hit['task'],'U')
        self.assertEqual(hit['bridge'],dict(index=2,u=1.,via=[]))

    def test_local_learning_uses_completed_blocks(self):
        from glueplan.pose_ranking import OnlineAirRanker, rank_air_poses
        rng=np.random.default_rng(32)
        inputs=rng.normal(size=(120,7))
        history=[(x,x[0]>0) for x in inputs]
        q=inputs[:8]
        weights=OnlineAirRanker()
        order=rank_air_poses(history[:24],q,weights=weights,target_gaps=np.arange(8))
        self.assertEqual(order,list(range(8)))
        self.assertIsNone(weights.model)
        result=rank_air_poses(history,q,weights=weights,target_gaps=np.arange(8))
        self.assertEqual(sorted(result),list(range(8)))
        self.assertEqual(weights.ranked,1)
        self.assertEqual(weights.cursor,120)
        self.assertIsNotNone(weights.model)
        self.assertIsNone(OnlineAirRanker().model)

    def test_unjoined_gives_no_bridge(self):
        hit=joint_entry(self.path,self.modes,arm=self,clearance=lambda q:-1.,weights=None,budget=4)
        self.assertFalse(hit['joined'])
        self.assertNotIn('bridge',hit)
        self.modes[0]['robot']='B'
        with self.assertRaises(ValueError):
            joint_entry(self.path,self.modes,arm=self,clearance=lambda q:.02,weights=None,budget=15)
