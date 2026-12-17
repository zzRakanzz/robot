import unittest
from glueplan.insertions import insert_trip

def path(q,events):
    return dict(q7=[[x]for x in q],time_s=list(range(len(q))),
        events=[dict(start=a,end=b,phase=p,task=k)for a,b,p,k in events])

class Insertions(unittest.TestCase):
    def test_advance_whole_stroke_once(self):
        from glueplan.insertions import advance_stroke
        p=path([0,1,2,3,4,5,6,7,0],[(0,2,'air','x'),(2,3,'glue','x'),
                                     (3,4,'air','y'),(4,7,'glue','y'),(7,8,'exit','y')])
        p['events'][3]['tool']='angled'
        calls=[]
        def leg(t,a,b):
            calls.append((t,a,b))
            return 2.
        out=advance_stroke(p,3,1,leg)
        self.assertEqual(calls,[('angled',[1],[4]),('angled',[7],[1])])
        jobs=[e for e in out['events'] if e['phase']=='glue']
        self.assertEqual([e['task'] for e in jobs],['y','x'])
        self.assertEqual(out['q7'][2:6],p['q7'][4:8])
        self.assertEqual(jobs[0]['end']-jobs[0]['start'],3.)
        self.assertEqual(out['q7'][-1],p['q7'][-1])
        self.assertEqual(p['events'][3]['phase'],'glue')
        adjusted=[[9],[10],[11],[12]]
        alt=advance_stroke(p,3,1,leg,reviewed_q7=adjusted)
        self.assertEqual(alt['q7'][2:6],adjusted)
        self.assertEqual(alt['q7'][-5:],p['q7'][-5:])
        with self.assertRaises(ValueError):advance_stroke(p,3,1,leg,reviewed_q7=adjusted[:-1])
        self.assertIsNone(advance_stroke(p,3,1,lambda t,x,y:None if y==[1] else 1.))
        with self.assertRaises(ValueError):advance_stroke(p,3,6,leg)

    def setUp(self):
        self.base=path([0,0,0,1,2,2,2,3,4,0],
            [(0,2,'wait',None),(2,4,'air','A'),(4,6,'hold',None),
             (6,8,'glue','A'),(8,9,'exit','A')])
        self.trip=path([1,5,6,1],[(0,1,'air','B'),(1,2,'glue','B'),(2,3,'exit','B')])
    def test_use_slack(self):
        out=insert_trip(self.base,self.trip,3,waits=[0,2],advance_s=1)
        self.assertEqual(out['time_s'][-1],9)
        self.assertEqual([e['start']for e in out['events']if e['phase']=='glue'],[3,6])
        self.assertEqual(out['q7'][-1],[0])
        self.assertTrue(all(x<y for x,y in zip(out['time_s'],out['time_s'][1:])))
    def test_protected_wait(self):
        out=insert_trip(self.base,self.trip,3)
        self.assertEqual(out['time_s'][-1],12)
    def test_no_extra_wait(self):
        self.assertEqual(insert_trip(self.base,self.trip,3,waits=[2])['time_s'][-1],10)
    def test_forbid_bead_cut(self):
        self.base['q7'][7]=[1]
        with self.assertRaises(ValueError):
            insert_trip(self.base,self.trip,7)
    def test_refuse_moving_hold(self):
        self.base['q7'][5]=[7]
        with self.assertRaises(ValueError):
            insert_trip(self.base,self.trip,3,waits=[2])
    def test_forbid_duplicate(self):
        self.trip['events'][1]['task']='A'
        with self.assertRaises(ValueError):
            insert_trip(self.base,self.trip,3)
    def test_incomplete_clock(self):
        self.trip['events'][-1]['end']=2.5
        with self.assertRaises(ValueError):
            insert_trip(self.base,self.trip,3)
    def test_discontinuous_events(self):
        self.base['events'][1]['start']=1
        with self.assertRaises(ValueError):
            insert_trip(self.base,self.trip,3)
    def test_no_unregistered_wait(self):
        with self.assertRaises(ValueError):
            insert_trip(self.base,self.trip,3,waits=[-1])
