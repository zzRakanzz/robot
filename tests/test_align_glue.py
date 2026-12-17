import unittest
from glueplan.align_glue import align, intersections, shifted

def trace(start,finish,span):
    t=[0.,start,finish,span]
    return dict(time_s=t,q7=[[0.],[0.],[1.],[1.]],
                events=[dict(start=a,end=b,phase=phase,tool='t',task='x' if phase=='glue' else None)
                        for a,b,phase in zip(t,t[1:],['wait','glue','wait'])])

class AlignGlue(unittest.TestCase):
    def test_move_two_clocks_and_keep_other_two(self):
        from glueplan.paired_glue import synchronize
        paths={k:trace(t,t+.5,6.)for k,t in zip('ABCD',[1.,4.,2.,2.])}
        result=synchronize(paths,lambda r,q:q,lambda x,y:.02,predict=lambda *args:.2)
        self.assertEqual(len(result['report']['checks']),6)
        self.assertEqual(set(result['alignment']['changes']),{'A','B'})
        self.assertEqual(result['alignment']['gain_s'],.5)
        self.assertIsNone(synchronize(paths,lambda r,q:q,lambda x,y:.001))
        self.assertEqual(list(intersections(paths)),[])

    def test_stationary_slack_preserves_bead_and_duration(self):
        for start in (.5,3.):
            paths={'A':trace(start,start+.5,5.),'B':trace(2.,2.5,5.)}
            calls=[]
            result=align(paths,lambda r,q:q,lambda x,y:.02,
                         predict=lambda p,pair,t:calls.append(t) or .1)
            self.assertTrue(calls)
            self.assertAlmostEqual(sum(b-a for a,b in intersections(result['paths'])),.5)
            self.assertLessEqual(result['report']['makespan_s'],5.)
            for p in result['paths'].values():
                e,=[e for e in p['events'] if e['phase']=='glue']
                self.assertAlmostEqual(e['end']-e['start'],.5)
    def test_reject_conflicts_even_when_ranked_safe(self):
        paths={'A':trace(1.,1.5,5.),'B':trace(2.,2.5,5.)}
        self.assertIsNone(align(paths,lambda r,q:q,lambda x,y:.002,predict=lambda *args:0.))
    def test_no_alteration_of_motion_as_wait(self):
        path=trace(1.,1.5,5.)
        path['q7'][0]=[.1]
        with self.assertRaises(ValueError):
            shifted(path,dict(left=0,right=2,shift_s=.2))
