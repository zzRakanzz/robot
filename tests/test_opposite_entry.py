import unittest
from types import SimpleNamespace
import numpy as np
from glueplan.opposite_entry import opposite_gates
from glueplan.joint_entry import joint_entry


class Opposite(unittest.TestCase):
    def test_use_launch_when_neighbour_has_only_an_interior_transfer(self):
        from glueplan.opposite_entry import staged_roots
        path=self.paths['A']
        path['q7']=[[.4,float(y),0.,0.,0.,0.,0.] for y in np.linspace(1.,-1.,11)]
        path['time_s']=list(range(11))
        path['events']=[dict(phase='air',start=0,end=6),
                        dict(phase='glue',task='prior',start=6,end=7,tool='X'),
                        dict(phase='air',start=7,end=9),self.events[1] | dict(start=9,end=10)]
        self.curves['prior']=[[2.,1.,0.],[3.,1.,0.]]
        gates=self.gates()
        self.assertEqual(len(gates),1)
        self.assertEqual(gates[0][3],'launch')
        def solve(ok):
            return staged_roots(gates,self.dst,np.array(self.dest['q7']),[2,3],ok,100)
        roots,used=solve(lambda q:True)
        self.assertGreater(len(roots),0)
        self.assertEqual(roots[0][2],2)
        self.assertAlmostEqual(roots[0][3][0][0],.15)
        self.assertAlmostEqual(roots[0][3][0][1],-.8)
        self.assertFalse(solve(lambda q:q[1]<.1)[0])
        self.assertLessEqual(used,100)

    def test_same_solve_group_resume_and_changed_gate(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from glueplan.station_fleet import _resume_entries
        calls,events=[],[]
        group=[dict(robot='A',task='x',process=dict(q7=[[0.]*7]))]
        def solve(path,modes,**kw):
            calls.append(list(kw['gates'])[0][-1].tolist())
            return dict(joined=True,mode_index=0,calls=17,bridge=dict(index=0,via=[[0.]*7]))
        with TemporaryDirectory() as folder:
            file=Path(folder)/'entries.json'
            def run(key='job',x=0.,budget=200):
                gates=(('x','donor',np.array([v])) for v in [x])
                return _resume_entries(file,key,solve,events.append)(
                    dict(q7=[[1.]*7]),group,gates=gates,budget=budget)
            expected=run()
            self.assertEqual(run(),expected)
            self.assertEqual(len(calls),1)
            self.assertEqual(events[0]['calls'],17)
            run(x=1.)
            run(budget=300)
            group[0]['process']['q7'][0][0]=1.
            run()
            run(key='other')
            self.assertEqual(calls,[[0.],[1.],[0.],[0.],[0.]])

    def test_failed_and_interrupted_searches_are_distinct(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import Mock
        from glueplan.station_fleet import _resume_entries
        solve=Mock(side_effect=[InterruptedError(),dict(joined=False,calls=60)])
        with TemporaryDirectory() as folder:
            file=Path(folder)/'entries.json'
            def run():
                return _resume_entries(file,'job',solve,lambda x:None)(
                    {},[dict(robot='arm',task='y')],budget=60,gates=())
            with self.assertRaises(InterruptedError):
                run()
            self.assertFalse(file.exists())
            self.assertFalse(run()['joined'])
            self.assertEqual(run()['calls'],60)
            self.assertEqual(solve.call_count,2)

    def setUp(self):
        def arm(y,x):
            b=np.eye(4)
            b[:2,3]=[x,y]
            return SimpleNamespace(base_zero=b,rail_sign=1.,axes=np.eye(3)[[2,1,1,0,1,0]],
                                   axis_bounds=np.tile([-2.,2.],(7,1)))
        self.dst=arm(3,.25)
        self.src=arm(1,0.)
        self.arms={('A','X'):self.src,('B','Y'):self.dst}
        self.events=[dict(phase='air',start=0,end=4),dict(phase='glue',task='origin',start=4,end=5,tool='X')]
        q=lambda x,a:[x,a,0.,0.,0.,0.,0.]
        self.paths={'A':dict(time_s=list(range(6)),events=self.events,
                    q7=[q(0,0),q(1,0),q(1,1),q(0,1),q(0,1),q(0,1)])}
        self.dest=dict(time_s=[0,1],events=[dict(phase='air',start=0,end=1)],q7=[q(1,0),q(1,0)])
        self.modes=[dict(task='target',robot='B',tool='Y',process=dict(q7=[q(-.25,-1)],source_u=[.5]))]
        self.curves={'origin':[[0,1,0],[.1,1,0]],'target':[[.1,3,0],[0,3,0]]}

    def gates(self):
        return list(opposite_gates(self.paths,self.curves,self.modes,self.arms,2.))

    def test_rail_origin_and_order(self):
        result=joint_entry(self.dest,self.modes,arm=self.dst,clearance=lambda q:.01,
                           weights=None,budget=500,gates=self.gates())
        self.assertEqual(result['donor'],'origin')
        self.assertEqual([q[:2] for q in result['bridge']['via']],[[.75,0.],[.75,-1.]])
        self.assertEqual(result['bridge']['u'],.5)
        self.assertLessEqual(result['calls'],500)

    def test_disallow_same_side_or_glue_as_air(self):
        self.src.base_zero[1,3]=3.
        self.assertFalse(self.gates())
        self.src.base_zero[1,3]=1.
        self.events[0]['phase']='wait'
        self.assertFalse(self.gates())

    def test_blocked_prefix_uses_budget(self):
        from glueplan.opposite_entry import staged_roots
        roots,used=staged_roots(self.gates(),self.dst,np.array(self.dest['q7']),[0,1],lambda q:False,1)
        self.assertEqual((roots,used),([],1))

    def test_queries_shared_with_new_opening_modes(self):
        from glueplan.fleet_repair import recover_missing
        from unittest.mock import patch
        self.dst.mount=np.eye(4)
        budgets=[]
        def search(*args, budget, **kw):
            budgets.append(budget)
            return dict(calls=budget,joined=False)
        hint=dict(task_id='target',robot_id='B',tool_symbol='Y',mode_id='first',
                  body_self_verified=True,current_numeric_pass=True,process=self.modes[0]['process'])
        with patch('glueplan.route_recovery.recovery_seeds',side_effect=lambda *a,**k:{'target':[]}), \
             patch('glueplan.route_recovery.recover_trip',return_value=dict(stage='connection')), \
             patch('glueplan.joint_entry.joint_entry',side_effect=search):
            recover_missing({'B':self.dest},{'target':self.curves['target']},self.arms,
                 None,None,None,None,allowed_waits=None,process_modes=[hint],entry_budget=201,
                 opening_search=lambda *args:[dict(self.modes[0],mode_id='second')])
        self.assertEqual(budgets,[101,100])

    def test_opposite_return_keeps_receiver_park_and_source_process(self):
        from copy import deepcopy
        from glueplan.opposite_entry import return_gates
        p=self.paths['A']
        p['events']=[dict(phase='glue',task='d',start=0,end=1,tool='X'),
                     dict(phase='exit',task='d',start=1,end=5,tool='X')]
        p['q7'][-1]=p['q7'][0].copy()
        p['q7'][1]=[0.,1.,0.,0.,0.,0.,0.]
        p['q7'][3][0]=.6
        p['q7'][4][0]=.25
        before=deepcopy((self.paths,self.modes))
        exits=list(return_gates(self.paths,self.modes,self.arms,2.))
        self.assertEqual(len(exits),1)
        self.assertEqual(exits[0][:2],('target','d'))
        self.assertEqual(exits[0][3],'return')
        self.assertEqual(exits[0][2][-1,:2].tolist(),[-.25,-1.])
        rec=joint_entry(self.dest,self.modes,arm=self.dst,clearance=lambda q:.01,
                        weights=None,budget=112,gates=iter(exits))
        self.assertEqual(rec['method'],'reverse_exit')
        self.assertEqual(rec['bridge']['index'],0)
        self.assertEqual(rec['bridge']['via'][0][:2],[0.,-1.])
        self.assertEqual(rec['bridge']['u'],.5)
        self.assertEqual((self.paths,self.modes),before)
        p['q7'][-1][0]=.25
        self.assertEqual(list(return_gates(self.paths,self.modes,self.arms,2.)),[])
        p['q7'][-1]=p['q7'][0].copy()
        self.src.base_zero[1,3]=3.
        self.assertEqual(list(return_gates(self.paths,self.modes,self.arms,2.)),[])
        self.src.base_zero[1,3]=1.
        p['events'][1]['phase']='glue'
        self.assertEqual(list(return_gates(self.paths,self.modes,self.arms,2.)),[])

    def test_taper_around_obstruction_preserves_endpoints_and_rail(self):
        from glueplan.opposite_entry import reverse_entry
        J=np.zeros((3,7))
        J[1,2]=1.
        self.dst.point_and_jacobian=lambda q:(None,None,J,None)
        line=np.zeros((17,7))
        line[:,0]=np.linspace(1.,-.25,17)
        line[:,1]=np.linspace(0.,-1.,17)
        before=line.copy()
        def valid(q):
            return abs(q[1]+.5)>.07 or q[2]>.015
        args=([('target','d',line,'return')],self.modes,self.dst,line[0],3)
        ok,n=reverse_entry(*args,valid,100)
        self.assertIsNotNone(ok)
        self.assertLessEqual(n,100)
        self.assertEqual(ok['bridge']['index'],3)
        q=np.vstack((line[0],ok['bridge']['via'],line[-1]))
        np.testing.assert_array_equal(q[:,0],line[:,0])
        np.testing.assert_array_equal(q[[0,-1]],line[[0,-1]])
        np.testing.assert_array_equal(line,before)
        self.assertTrue(all(valid(z) for z in q))
        hit,n=reverse_entry(*args,valid,10)
        self.assertIsNone(hit)
        self.assertEqual(n,10)
        self.assertIsNone(reverse_entry(*args,lambda q:False,100)[0])


class DryRelays(unittest.TestCase):
    def test_try_short_link_first_and_preserve_long_entry(self):
        from glueplan.joint_entry import suggest_relays
        q=lambda x: [x,0.,0.,0.,0.,0.,0.]
        path=dict(q7=[q(0),q(.8),q(.81),q(.82)],time_s=[0,1,2,3],
                  events=[dict(phase='air',start=0,end=1),
                          dict(phase='glue',start=1,end=3)])
        original=dict(index=0,u=0.,via=[q(.5)])
        mode=dict(process=dict(q7=[q(.3),q(.81)],source_u=[0.,1.]),bridges=[original])
        other=dict(process=dict(q7=[q(.5),q(.4)],source_u=[0.,1.]))
        for _ in range(2):
            suggest_relays(path,[mode,other])
        self.assertEqual(mode['bridges'],[dict(index=1,u=1.,via=[]),original])
        self.assertNotIn('bridges',other)

    def test_never_splice_into_processing_or_stationary_wait(self):
        from glueplan.joint_entry import suggest_relays
        path=dict(q7=[[0.]*7]*3,time_s=[0,1,2],
                  events=[dict(phase='wait',start=0,end=1),
                          dict(phase='glue',start=1,end=2)])
        mode=dict(process=dict(q7=[[0.]*7],source_u=[0.]))
        suggest_relays(path,[mode])
        self.assertNotIn('bridges',mode)
