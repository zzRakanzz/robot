import unittest
from glueplan.nearby_strokes import nearby_strokes, shared_bridge


class TestNeighbor(unittest.TestCase):
    def test_approach_rank_uses_moving_axes_and_available_slack(self):
        from glueplan.nearby_strokes import excursion_order
        path=dict(time_s=[0.,1.,2.,3.],q7=[[0.,0.],[0.,0.],[4.,1.],[0.,0.]],
                  events=[dict(phase='air',start=0.,end=1.),dict(phase='glue',start=1.,end=3.)])
        paths={'busy':path,'free':dict(path,time_s=[0.,1.,2.,3.]),
               'last':dict(time_s=[0.,10.])}
        score=excursion_order(paths,[2.,1.],lambda r,p:[])
        mode=dict(robot='busy',process=dict(q7=[[4.,1.],[6.,1.]],durations_s=[3.]))
        # The near node inside glue is ineligible. The two second rail
        # approach is charged twice and the dry return takes one second.
        self.assertEqual(score(mode),(1.,5.))
        paths['last']['time_s'][-1]=15.
        self.assertEqual(excursion_order(paths,[2.,1.],lambda r,p:[])(mode),(0.,5.))
        self.assertEqual(excursion_order(paths,[4.,1.],lambda r,p:[])(mode),(0.,2.5))

    def test_cycle_retraces_only_when_valve_closed(self):
        from glueplan.nearby_strokes import local_cycle
        from glueplan.insertions import _check_clock
        modes=[dict(task=k,robot='R',tool='A',
                    process=dict(q7=[[x],[x+1],[x+2]],durations_s=[1.,2.]))
               for k,x in [('a',0),('b',4),('c',8)]]
        links=[dict(a='a',b='b',i=1,j=0,route=[[1],[4]]),
               dict(a='c',b='b',i=1,j=1,route=[[9],[5]])]
        dt=lambda a,b:abs(a[0]-b[0])
        plan=local_cycle(modes,links,duration=dt)
        _check_clock(plan)
        self.assertFalse(plan['joint_verified'])
        self.assertEqual(plan['q7'][0],plan['q7'][-1])
        self.assertEqual(sorted(plan['order']),['a','b','c'])
        self.assertAlmostEqual(plan['air_s']+9.,plan['time_s'][-1])
        for e in plan['events']:
            if e['phase']=='glue':
                i,j=[plan['time_s'].index(e[k]) for k in ('start','end')]
                self.assertEqual(plan['q7'][i:j+1],modes[ord(e['task'])-97]['process']['q7'])
        with self.assertRaises(ValueError):
            local_cycle(modes,links[:1],duration=dt)
        with self.assertRaises(ValueError):
            local_cycle(modes,[dict(links[0],i=0),links[1]],duration=dt)
        with self.assertRaises(ValueError):
            local_cycle([modes[0],dict(modes[1],tool='B')],links,duration=dt)

    def test_filter_and_reverse_air_only(self):
        a=dict(task='x',robot='A',process=dict(source_u=[0.,.5,1.],q7=[[.1,0.],[.2,0.],[.3,0.]]))
        b=dict(task='y',robot='A',process=dict(source_u=[0.,1.],q7=[[.02,.01],[.1,.01]]))
        c=dict(b,robot='B')
        rows=nearby_strokes([a,b,c],{'A':[1.,2.]})
        self.assertEqual(len(rows),1)
        dt,source,i,target,j=rows[0]
        self.assertAlmostEqual(dt,.005)
        self.assertEqual((i,j),(0,1))
        path=shared_bridge(a,dict(index=7,via=[],u=1.),b,i,j)
        self.assertEqual(path,dict(index=7,via=[[.3,0.],[.2,0.],[.1,0.]],u=1.))
        self.assertEqual(a['process']['q7'][0],[.1,0.])
        with self.assertRaises(ValueError):
            shared_bridge(a,{},c,i,j)
        self.assertFalse(nearby_strokes([a,b],{'A':[1.,.01]}))
