import unittest
from unittest.mock import patch
from glueplan.advance_graph import AdvanceGraph,advance_fleet,choose_bound


def path(name,segments):
    times=[0.]
    q=[[0.]*7]
    events=[]
    for phase,dt in segments:
        events.append(dict(start=times[-1],end=times[-1]+dt,phase=phase,
                           task=name if phase=='glue' else None,tool='a'))
        q.append([q[-1][0]+float(phase!='wait')]+[0.]*6)
        times.append(times[-1]+dt)
    return dict(events=events,q7=q,time_s=times)


def fixture():
    a=path('left',[('air',4.),('glue',2.),('exit',2.)])
    b=path('right',[('wait',2.),('air',3.),('glue',2.),('exit',1.)])
    return dict(paths={'back':a,'front':b},pending=[],report={'passed':True})


def duration(r,tool,x,y,dt):
    return dt*.5


def pose(robot,q):
    return q[0]


class TestAdvanceGraph(unittest.TestCase):
    def test_maximal_and_overlap(self):
        f=fixture()
        out=advance_fleet(f,duration,pose,lambda a,b:.1)
        self.assertEqual(out['paths']['back']['time_s'],[0.,2.,4.,5.])
        self.assertEqual(out['paths']['front']['time_s'][2:],[3.,5.,5.5])
        self.assertEqual(out['execution_metrics']['simultaneous_all_s'],1.)
        self.assertEqual(out['paths']['back']['q7'],f['paths']['back']['q7'])
        self.assertEqual(f['paths']['back']['time_s'],[0.,4.,6.,8.])
        self.assertAlmostEqual(out['advance_graph']['saved_s'],2.5)

    def test_mid_edge_gap_reduced(self):
        graph=AdvanceGraph(fixture()['paths'],duration)
        p=graph.solve({})
        link,pair,local=graph.conflict(p,('back','front'),1.)
        a,b=local
        self.assertLess(a,b)
        new=graph.solve({link:.5*(b-a)})
        from glueplan.advance_graph import _arrival
        t=[_arrival(new,graph,r,v) for r,v in zip(pair,local)]
        self.assertGreaterEqual(t[1]-t[0],.5*(b-a)-1e-10)

    def test_stationary_end(self):
        graph=AdvanceGraph(fixture()['paths'],duration)
        trial=graph.solve({})
        _,order,local=graph.conflict(trial,('front','back'),5.75)
        self.assertEqual(order,('front','back'))
        self.assertEqual(local,(8.25,8.75))

    def test_temporal_rank_changes_bound(self):
        paths={'x':path('x',[('air',10.)]),'y':path('y',[('air',10.)])}
        graph=AdvanceGraph(paths,lambda r,t,x,y,d: d if r=='x' else d*.2)
        link,order,local=graph.conflict(graph.solve({}),('x','y'),1.)
        choice,_=choose_bound(graph,{},link,order,local,None)
        learned,_=choose_bound(graph,{},link,order,local,
                                lambda p,pair,t:float(p['y']['time_s'][-1]<9.))
        self.assertGreater(choice['bound_s'],learned['bound_s'])
        self.assertEqual(learned['bound_s'],1.)

    def test_disable_partial(self):
        f=fixture()
        f['pending']=['c']
        self.assertIs(advance_fleet(f,None,None,None),f)

    def test_failed_proof_retains_clock(self):
        f=fixture()
        with patch('glueplan.advance_graph.check_peers',
                   side_effect=[{'passed':True},{'passed':False,'time_s':1.,'pair':('back','front')}]):
            out=advance_fleet(f,duration,pose,lambda a,b:.1,limit=1)
            self.assertIs(out,f)

    def test_limited_motion_no_slack(self):
        f=fixture()
        f['paths']['front']['events'][0]['task']='required'
        self.assertIs(advance_fleet(f,lambda *args:args[-1],pose,lambda a,b:.1),f)

    def test_bad_limits(self):
        with self.assertRaises(ValueError):
            AdvanceGraph(fixture()['paths'],lambda *args:-1.)
        f=fixture()
        f['paths']['front']['q7'][1][0]=.4
        with self.assertRaises(ValueError):
            AdvanceGraph(f['paths'],duration)

