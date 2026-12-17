import unittest
from glueplan.align_blocks import align_blocks, advance_block, delay_tail, overlap


def arm(x,lag):
    return dict(time_s=[0.,lag,lag+1,lag+2,lag+3,lag+4,lag+5],
                q7=[[x],[x],[x+1],[x+2],[x],[x],[x+1]],
                events=[dict(start=a,end=b,phase=s) for a,b,s in [
                    (0.,lag,'wait'),(lag,lag+1,'air'),(lag+1,lag+2,'glue'),
                    (lag+2,lag+3,'exit'),(lag+3,lag+4,'wait'),(lag+4,lag+5,'air')]])


class TestAlignment(unittest.TestCase):
    def test_shared_interval(self):
        paths={'a':arm(0,3),'b':arm(10,1)}
        self.assertEqual(overlap(paths),0)
        result=align_blocks(paths,lambda r,q:q[0],lambda x,y:abs(x-y))
        self.assertEqual(result['overlap_s'],1.)
        self.assertEqual(result['report']['makespan_s'],8.)
        self.assertEqual(result['shifted_s']['a'],-2.)
        self.assertEqual(result['paths']['a']['time_s'][-1],8.)
        self.assertIsNone(align_blocks(paths,lambda r,q:q[0],lambda x,y:0.))

    def test_stationary_pause(self):
        p=arm(0,2)
        self.assertEqual(delay_tail(p,1,0)['time_s'][-1],8)
        self.assertIsNone(delay_tail(p,1,7))
        with self.assertRaises(ValueError):advance_block(p,2)
        p['q7'][1][0]=.1
        with self.assertRaises(ValueError):advance_block(p,1)
