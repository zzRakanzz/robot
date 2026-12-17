import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from bridge_local import repair_bridge
from cold_station import groups,run,solve,read


def installation():
    def arm(x,y):
        base=np.eye(4)
        base[:2,3]=x,y
        return SimpleNamespace(base_zero=base,rail_sign=1,
                               axis_bounds=np.array([[0.,2.]]*7),mount=np.eye(4))
    models={'rear':arm(2,2),'front':arm(0,2),'peer':arm(0,-2)}
    paths={'first':[[.1,-.4,.5]],'inside':[[2.1,-.4,.5]],
           'last':[[3.8,-.4,.5]],'excluded':[[.1,.4,.5]]}
    from unittest.mock import Mock
    return SimpleNamespace(learning=Mock(),physical=models,curves=paths,arms={(r,'outlet'):m for r,m in models.items()},
        allowed={k:(set() if k=='excluded' else set(models)) for k in paths},samples=[],
        regs={r:{'initial_q7':[0.]*7}for r in models},speeds=np.ones(7))


def windows(*_):
    return np.array([[2.4,1,.2],[.9,1,.15],[3.1,1,.13]]),.7


class TestColdStation(unittest.TestCase):
    def test_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            (dest/'old').touch()
            with self.assertRaises(ValueError):run(None,dest,1)

    @patch('aperture.side_openings',windows)
    def test_order(self):
        _,choices=groups(installation())
        self.assertEqual(choices['first'][0],('front',0,-1,1))
        self.assertEqual(choices['inside'][0],('rear',1,1,-1))
        self.assertEqual(choices['last'][0],('rear',2,1,1))
        self.assertFalse(choices['excluded'])

    @patch('aperture.side_openings',windows)
    def test_failed_owner(self):
        calls=[]
        def recover(r,w,plane,curves,*args,**kw):
            calls.extend((r,k)for k in curves)
            return dict(trips={k:True for k in curves if not (r=='front' and k=='first')})
        with tempfile.TemporaryDirectory() as tmp,patch('window_batch.recover_window_group',recover),patch('cold_station.prepare',lambda a,*_:groups(a)):
            out=solve(installation(),Path(tmp),lambda *args:None,passes=3)
            progress=read(Path(tmp)/'progress.json')
            self.assertFalse(progress['joint_verified'])
            self.assertEqual(progress['pending'],['excluded'])
            self.assertEqual(set(out['rear']),{'first','inside','last'})
            self.assertEqual(len(calls),4)

    def test_local_repair(self):
        arm=SimpleNamespace(axis_bounds=np.array([[-1.,1.]]*7))
        node=[.04]+[0.]*6
        row=dict(process=dict(q7=[node],source_u=[.5]),bridge=dict(via=[],u=.5))
        def gap(q):return -1 if abs(q[0]-.02)<.005 and abs(q[1])<.001 else .002
        args=([0.]*7,row,arm,gap,lambda x,y:.2)
        self.assertIsNone(repair_bridge(*args,limit=1))
        result=repair_bridge(*args)
        self.assertTrue(result['bridge']['via'])
        self.assertFalse(row['bridge']['via'])
        self.assertIs(result['process'],row['process'])

    @patch('aperture.side_openings',lambda *args:([],None))
    def test_missing_openings(self):
        _,choices=groups(installation())
        self.assertFalse(any(choices.values()))

from rail_adaptation import rail_layout, features, learn, rank, adapt


def reg(x,low,high,sign,track):
    m=np.eye(4);m[0,3]=x
    return dict(rail_id=track,world_from_base_zero_m=m,
                fixed_e1_interval_m=(low,high),
                e1_world_displacement_per_m=[sign,0.,0.],
                initial_q7=[.2]*7)


class TestRailLearning(unittest.TestCase):
    def test_registered_endpoints(self):
        regs=dict(a=reg(1.,-1.5,.6,-1,'west'),b=reg(2.,.5,1.9,1,'east'))
        result=rail_layout(regs,3.2)
        self.assertEqual(result['arms']['a']['x_m'],[.4,2.5])
        self.assertEqual(result['arms']['b']['x_m'],[2.5,3.9])
        self.assertEqual(result['collinear_pairs'][0]['relation'],'adjacent')
        regs['b']['fixed_e1_interval_m']=(.7,2.)
        self.assertEqual(rail_layout(regs,3.2)['collinear_pairs'][0]['relation'],'disjoint')

    def test_unsupported(self):
        a=reg(0.,-1.,1.,1,'a')
        with self.assertRaises(ValueError):rail_layout({'1':a,'2':a},2.)
        a['e1_world_displacement_per_m']=[0,1,0]
        with self.assertRaises(ValueError):rail_layout({'1':a},2.)

    def test_translation_and_axis_direction(self):
        m=installation().physical['rear']
        m.pivots=np.array([[0.,0.,0.],[0,0,1.]])
        def vec(dx,park):
            return features(m,park,[dx+2.3,1,.2],.9,
                         [[2.5+dx,0,.4],[2.6+dx,.1,.5]],1,-1)
        x=vec(0.,.4)
        m.base_zero[0,3]+=5.
        np.testing.assert_allclose(x,vec(5.,.4))
        m.rail_sign=-1.
        m.axis_bounds[0]=[-2.,0.]
        np.testing.assert_allclose(x,vec(5.,-.4))

    def test_signal(self):
        self.assertIsNone(learn([[1]]*8,[True]*8))
        x=np.repeat([[-1.],[1.]],5,axis=0)
        model=learn(x,[False]*5+[True]*5)
        self.assertGreater(rank(model,x[-1]),rank(model,x[0]))
        with tempfile.TemporaryDirectory()as d:
            f=Path(d)/'weights.npz'
            np.savez(f,**model)
            with np.load(f,allow_pickle=False)as loaded:
                np.testing.assert_allclose(rank(loaded,x),rank(model,x))

    def test_balance(self):
        choices={k:[('one',1,1,1),('two',1,1,1)] for k in range(4)}
        rows={(k,g[0]):dict(clear=True,features=[1.,1.],dispense_s=1.,approach_s=1.,
                            rail_s=0.) for k,seq in choices.items() for g in seq}
        stats,_=adapt(rows,choices)
        self.assertEqual(stats['first_trials'],{'one':2,'two':2})
        self.assertFalse(stats['trained'])
        self.assertEqual(sum(map(len,choices.values())),8)
