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
    return SimpleNamespace(physical=models,curves=paths,arms={(r,'outlet'):m for r,m in models.items()},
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
        with tempfile.TemporaryDirectory() as tmp,patch('window_batch.recover_window_group',recover):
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
