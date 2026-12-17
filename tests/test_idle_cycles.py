import unittest
from glueplan.idle_cycles import initial_cycles


def make():
    return dict(q7=[[x] for x in (0,0,1,2,1,3,1,0)],
                time_s=[0,4,5,6,7,8,9,10],
                events=[dict(start=a,end=b,phase=p) for a,b,p in [
                  (0,4,'wait'),(4,5,'air'),(5,6,'glue'),(6,7,'exit'),
                  (7,8,'glue'),(8,9,'exit'),(9,10,'air')]])


class IdleCycles(unittest.TestCase):
    def test_exact_fit(self):
        options=initial_cycles(make())
        self.assertEqual([(x['begin'],x['end']) for x in options],[(2,4),(4,6)])
        self.assertEqual(options[0]['gain_s'],2)
        self.assertEqual(options[0]['idle_s'],0)
        self.assertEqual(options[0]['tasks'],1)

    def test_no_partial_glue(self):
        p=make()
        p['events'][2:5]=[dict(start=5,end=8,phase='glue')]
        self.assertEqual(initial_cycles(p),[])

    def test_wait_at_end(self):
        p=make()
        p['events'][-1]['phase']='hold'
        self.assertEqual(initial_cycles(p),[])

    def test_no_home(self):
        p=make()
        p['q7'][-1]=[9]
        self.assertEqual(initial_cycles(p),[])
