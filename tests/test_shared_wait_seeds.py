import unittest
from copy import deepcopy
from glueplan import propose_shared_wait_seeds

def chain(start):
    return dict(time_s=[0,start,start+2,start+5],q7=[[0],[0],[1],[1]],events=[
        dict(phase='wait',start=0,end=start),
        dict(phase='glue',start=start,end=start+2),
        dict(phase='hold',start=start+2,end=start+5)])

class SharedWaitTests(unittest.TestCase):
    def test_preserve_overlap(self):
        src={'a':chain(2),'b':chain(3)}
        prev=deepcopy(src)
        rows=list(propose_shared_wait_seeds(src,resolution_s=1))
        self.assertEqual({i['side']for p,i in rows},{'before','after'})
        for p,i in rows:
            self.assertFalse(i['peer_time_verified'])
            for r in src:
                t=p[r]['time_s']
                self.assertAlmostEqual(t[-1],src[r]['time_s'][-1]-i['saved_s'])
                self.assertAlmostEqual(t[2]-t[1],2.)
                self.assertTrue(all(a<b for a,b in zip(t,t[1:])))
                self.assertEqual(p[r]['q7'],src[r]['q7'])
            self.assertAlmostEqual(p['a']['time_s'][2]-p['b']['time_s'][1],1.)
        rows[0][0]['a']['q7'][0][0]=999
        self.assertEqual(src,prev)

    def test_no_overlap(self):
        self.assertEqual(list(propose_shared_wait_seeds({'a':chain(2),'b':chain(5)})),[])

    def test_moving_wait_excluded(self):
        p=chain(3);p['q7'][0]=[1]
        with self.assertRaises(ValueError):list(propose_shared_wait_seeds({'a':p,'b':chain(3)}))

    def test_bad_resolution(self):
        with self.assertRaises(ValueError):list(propose_shared_wait_seeds({'a':chain(2)},resolution_s=0))
