import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from station_learning import Learning,Coordination,rank


class TestLearning(unittest.TestCase):
    def test_independent_and_continuation(self):
        with tempfile.TemporaryDirectory()as root:
            root=Path(root)
            state=Learning(root,'test')
            for section in state.heads:
                shape={'allocation':(16,),'coordination':(8,16),'recovery':(18,)}[section]
                for i in range(12):
                    state.observe(section,np.ones(shape)*(2*(i%2)-1),i%2==1)
                state.fit(section)
                self.assertEqual(state.revisions[section],1)
                self.assertGreater(rank(state.models[section],np.ones(shape)),
                                   rank(state.models[section],-np.ones(shape)))
            path=root/'weights.npz'
            with self.assertRaises(ValueError):Learning(root,'other',path)
            self.assertFalse(Learning(root,'test').models)
            continued=Learning(root,'test',path)
            for section in state.heads:
                for k,v in continued.models[section].items():
                    np.testing.assert_array_equal(v,state.models[section][k])
                for x,y in state.cache[section]:continued.observe(section,x,y)
                continued.fit(section)
                self.assertEqual(continued.revisions[section],2)
                self.assertFalse(np.array_equal(continued.models[section]['W'],state.models[section]['W']))
            self.assertFalse(np.array_equal(state.models['coordination']['attention'],
                                           continued.models['coordination']['attention']))
            self.assertEqual(set(f.name for f in root.iterdir()),{'weights.npz','training.json'})

    def test_insufficient_feedback(self):
        with tempfile.TemporaryDirectory()as folder:
            state=Learning(folder,'case')
            for i in range(30):state.observe('recovery',np.array([i,1]),False)
            state.fit('recovery')
            self.assertNotIn('recovery',state.models)

    def test_history_cutoff(self):
        a=SimpleNamespace(axis_bounds=np.tile([-1.,1.],(7,1)),base_zero=np.eye(4),rail_sign=-1.)
        p={'time_s':[0.,1.,2.],'q7':[[0.]*7,[.5]*7,[1.]*7]}
        q={'time_s':[0.,1.,2.],'q7':[[0.]*7,[.5]*7,[-1.]*7]}
        model=Coordination(None,{'A':a,'B':a})
        def history(path):
            return model.history({'A':p,'B':path},'A','B',[1.3],[1.3])
        self.assertEqual(history(p).shape,(1,8,16))
        np.testing.assert_array_equal(history(p),history(q))

    def test_automatic_station_library(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp)
            bank=root/'models'
            for n in (1,2):
                folder=root/str(n)
                folder.mkdir()
                st=Learning(folder,'a'*64,model_dir=bank)
                self.assertEqual(st.start['allocation'],n-1)
                for i in range(10):st.observe('allocation',np.array([i*.5,1.]),i<5)
                st.fit('allocation')
                self.assertEqual(len(list(bank.rglob('*.npz'))),1)
            other=Learning(root,'b'*64,model_dir=bank)
            self.assertFalse(other.models)
            self.assertFalse(Learning(root,'a'*64).models)
            self.assertEqual(Learning(root,'a'*64,model_dir=bank).start['allocation'],2)
