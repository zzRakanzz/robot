from pathlib import Path
import sys, tempfile
import numpy as np
import unittest
from cold_station import checkpoint, restore, reload_learning, digest, save
from station_learning import Learning
from time import perf_counter

class TestResume(unittest.TestCase):
    def test_identical_update_after_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            m=Learning(dest,'example')
            def feed(net,lo,hi):
                for i in range(lo,hi):
                    net.observe('recovery',np.array([i/100,i%3]),i%2)
            feed(m,0,75)
            state=dict(previous_s=0.,config={'passes':2},files={})
            checkpoint(dest,state,m,perf_counter())
            n=Learning(dest,'example')
            reload_learning(n,restore(dest,state['config'])['learning'])
            for v in (n,m):
                feed(v,75,128)
            self.assertEqual(n.revisions,m.revisions)
            self.assertEqual(n.observed,m.observed)
            for k,w in n.models['recovery'].items():
                np.testing.assert_array_equal(w,m.models['recovery'][k])

    def test_reject_other_job_modified_group_and_finished_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            f=dest/'search.json'
            save(f,{'a':1})
            config={'passes':2,'source':'station'}
            state=dict(previous_s=0.,config=config,files={f.name:digest(f)})
            checkpoint(dest,state,Learning(dest,'example'),perf_counter())
            for changed in (dict(config,passes=1),dict(config,source='other')):
                with self.assertRaisesRegex(ValueError,'configuration'):restore(dest,changed)
            save(f,{'a':2})
            with self.assertRaisesRegex(ValueError,'changed'):restore(dest,config)
            save(dest/'summary.json',{})
            with self.assertRaisesRegex(ValueError,'Completed'):restore(dest,config)
