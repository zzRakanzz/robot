import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from prefix import add_excursions
from test_passage import excursion
from window_batch import recover_window_group, branch_options


def pose(r,q):
    return r,tuple(q)


class Batch(unittest.TestCase):
    def setUp(self):
        self.base = dict(paths={r:excursion(r,1) for r in 'abcd'},pending=['x','y','z'])
        self.add = dict(a=[excursion('x',2),excursion('y',2)])
        self.park = dict(time_s=[0.,1.],q7=[[0.]*7]*2,
                         events=[dict(phase='hold',task=None,tool=None,start=0.,end=1.)])

    def test_merge_review(self):
        old=deepcopy(self.base)
        result=add_excursions(self.base,self.add,pose,lambda a,b:.2)
        self.assertEqual(self.base,old)
        self.assertEqual(result['pending'],['z'])
        self.assertEqual(len(result['report']['checks']),6)
        self.assertEqual(result['report']['makespan_s'],13.)

    def test_reject_conflict_with_idle_arm(self):
        self.assertIsNone(add_excursions(self.base,self.add,pose,lambda a,b:0.))

    def test_duplicate_and_initial_state(self):
        with self.assertRaises(ValueError):
            add_excursions(self.base,dict(a=[excursion('b',1)]),pose,lambda a,b:.2)
        self.add['a'][0]['q7'][0][0]=1.
        self.add['a'][0]['q7'][-1][0]=1.
        with self.assertRaises(ValueError):
            add_excursions(self.base,self.add,pose,lambda a,b:.2)

    def test_missing_stroke_report(self):
        model=SimpleNamespace(mount=np.eye(4),axis_bounds=np.zeros((7,2)),base_zero=np.eye(4))
        with patch('window_batch._candidates',return_value=(None,'port',{},set())):
            result=recover_window_group('a',(1.,1.,.2),.5,{'z':[]},{'port':model},
                                        self.park,np.ones(7),None,None)
        self.assertEqual(result['missing_strokes'],['z'])
        self.assertEqual(result['trips'],{})

    def test_branch_bounds_and_immutability(self):
        m=SimpleNamespace(axis_bounds=np.array([[-1.,1.]]*7))
        row=dict(task='x',process=dict(q7=[[.1]*7,[.2]*7],source_u=[0.,1.]))
        prefix=[dict(bridge=dict(via=[[0.]*7]))]
        old=deepcopy(row)
        options=list(branch_options(prefix,row,m,np.ones(7)))
        self.assertEqual(len(options),2)
        self.assertEqual(options[0][2]['bridge']['u'],0.)
        self.assertEqual(row,old)

    def test_window_relative_to_actual_rail(self):
        from window_batch import entry_modes
        arm=SimpleNamespace(axis_bounds=np.array([[-1.,1.]]*7),rail_sign=-1.,
                            base_zero=np.eye(4))
        for sign in (-1.,1.):
            arm.rail_sign=sign
            for offset in (-.06,.06,1.):
                self.assertEqual(entry_modes(arm,(offset,1.,.2),1),(False,True))
            self.assertEqual(entry_modes(arm,(1.2,1.,.2),1),(True,False))
            self.assertEqual(entry_modes(arm,(1.2,1.,.2),-1),(False,))

    def test_retry_after_blocked_fold(self):
        arm=SimpleNamespace(axis_bounds=np.array([[-1.,1.]]*7),rail_sign=-1.,
                            base_zero=np.eye(4),mount=np.eye(4))
        cand=(None,'port',{'k':{}},set())
        with patch('window_batch._candidates',return_value=cand),patch('window_batch.Portal')as model:
            model.return_value.connect.return_value=None
            rec=recover_window_group('a',(.1,1.,.2),.5,{'k':[]},{'port':arm},
                                     self.park,np.ones(7),None,None)
            self.assertEqual(rec['failure'],'entry')
            self.assertEqual([t['fold']for t in rec['entry_trials']],[False,True])
            self.assertEqual(model.return_value.connect.call_count,2)

    def test_bad_entry(self):
        self.park['events'][0]['phase']='wait'
        with self.assertRaises(ValueError):
            recover_window_group('a',(1.,1.,.2),.5,{}, {},self.park,np.ones(7),None,None)


if __name__=='__main__':
    unittest.main()
