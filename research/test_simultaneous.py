import unittest
from test_passage import excursion
from glueplan.fleet_launch import delayed
from simultaneous import synchronize


class CommonClock(unittest.TestCase):
    @staticmethod
    def solve(paths,limit,overlap,gap=.012):
        return synchronize(paths,lambda r,q:(r,tuple(q)),lambda a,b:gap,
                           horizon=limit,common_s=overlap,rounds=3)

    def test_joint(self):
        paths={r:excursion(r,1) for r in 'abcd'}
        paths['a']=delayed(paths['a'],.5)
        result=self.solve(paths,6.,.75)
        self.assertTrue(result['report']['passed'])
        self.assertEqual(len(result['report']['checks']),6)
        events=[next(e for e in p['events']if e['phase']=='glue')
                for p in result['paths'].values()]
        self.assertGreaterEqual(min(e['end']for e in events)-max(e['start']for e in events),.75)
        self.assertTrue(all(abs(e['end']-e['start']-1.)<1e-8 for e in events))

    def test_no_stretch(self):
        paths={r:excursion(r,1) for r in 'abc'}
        self.assertIsNone(self.solve(paths,12.,1.1))

    def test_fails_closed(self):
        paths={r:excursion(r,1) for r in 'ab'}
        self.assertIsNone(self.solve(paths,5.,.25,.002))
        self.assertIsNone(self.solve(paths,4.,.25))

    def test_probe_is_not_evidence(self):
        paths={r:excursion(r,1) for r in 'ab'}
        self.assertIsNone(synchronize(paths,lambda r,q:r,lambda a,b:.002,
                          horizon=6.,probe=(lambda r,q:r,lambda a,b:.05),rounds=2))

    def test_reordered_blocks(self):
        from glueplan.window_schedule import _join
        from simultaneous import _change, _blocks
        import numpy as np
        p=_join([excursion('x',1),excursion('y',2)])
        q,t,ids=_change(p,np.arange(11.),_blocks(p),(1,0))
        self.assertEqual([e['task']for e in q['events']if e['phase']=='glue'],['y','x'])
        self.assertEqual(q['q7'],[p['q7'][i]for i in ids])
        np.testing.assert_array_equal(t,p['time_s'])
        paths=dict(a=p,b=excursion('z',1))
        result=synchronize(paths,lambda r,q:r,lambda a,b:.01,
                           horizon=11.,common_s=.2,order_limit=4)
        self.assertTrue(result['report']['passed'])
        self.assertEqual(sorted(result['block_order']['a']),[0,1])

    def test_wait_cannot_move_as_a_block(self):
        paths=dict(a=delayed(excursion('a',1),.5),b=excursion('b',3))
        with self.assertRaises(ValueError):
            synchronize(paths,lambda r,q:r,lambda a,b:.2,horizon=10.,order_limit=4)
