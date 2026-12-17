import unittest
from glueplan.loop_exchange import loop_exchanges
from collections import Counter

class TestExchange(unittest.TestCase):
    def setUp(self):
        self.path=dict(time_s=list(range(7)),q7=[[i]for i in [0,1,2,0,3,4,0]],
            events=[dict(phase=k,start=i,end=i+1,task='a' if i<3 else 'b',tool='t')
                for i,k in enumerate(['air','glue','air','air','glue','exit'])])

    def test_directed_segments_remain_intact(self):
        row,=loop_exchanges(self.path)
        p=row['path']
        self.assertEqual([e['task']for e in p['events']if e['phase']=='glue'],['b','a'])
        def signature(x):
            q=[tuple(a)for a in x['q7']]
            return Counter(zip(q,q[1:]))
        self.assertEqual(signature(p),signature(self.path))
        self.assertEqual(p['events'][-1]['phase'],'exit')
        self.assertEqual(p['events'][-1]['task'],'a')
        self.assertEqual(p['time_s'][-1],6.)

    def test_exact_axis_match_and_tool_required(self):
        self.path['q7'][3]=[1.e-8]
        self.assertFalse(list(loop_exchanges(self.path)))
        self.path['q7'][3]=[0]
        self.path['events'][3]['tool']='other'
        self.assertFalse(list(loop_exchanges(self.path)))


from glueplan.loop_exchange import _closed_trips,_reverse_visits,reorder_and_reserve
from glueplan.fleet_export import transitions
from copy import deepcopy


class TestClosedVisits(unittest.TestCase):
    @staticmethod
    def chain(hold=0.):
        from glueplan.fleet_launch import delayed
        # Two excursions share no origin. All links to the bases run dry.
        steps=[0.,1.,2.,1.,4.,5.,4.,0.]
        phases=['air','glue','exit','air','glue','exit','exit']
        events=[dict(start=float(i),end=float(i+1),phase=phase,task='a' if i<=2 else 'b',
                     tool='s' if i<=2 else 't') for i,phase in enumerate(phases)]
        return delayed(dict(time_s=list(map(float,range(len(steps)))),q7=[[q] for q in steps],events=events),hold)

    def test_reverse_spine_only(self):
        p=self.chain()
        self.assertEqual(_closed_trips(p),[(1,3),(4,6)])
        orig=deepcopy(p)
        calls=[]
        q=_reverse_visits(p,_closed_trips(p),lambda t,x,y,dt:calls.append((x,y)) is None)
        self.assertEqual(calls,[([0.],[4.]),([4.],[1.]),([1.],[0.])])
        self.assertEqual([s[0]for s in q['q7']],[0.,4.,5.,4.,1.,2.,1.,0.])
        self.assertEqual([(e['task'],e['tool'])for e in q['events'] if e['phase']=='glue'],[('b','t'),('a','s')])
        ev=transitions('arm',q,'s')
        for code in ['DISPENSE_START','DISPENSE_END','TASK_COMPLETE']:
            self.assertEqual([e['seam_id']for e in ev if e['event_code']==code],['b','a'])
        self.assertEqual(orig,p)

    def test_time_or_axis_failure(self):
        p=self.chain()
        self.assertIsNone(_reverse_visits(p,_closed_trips(p),lambda *args:False))
        p['q7'][3][0]+=.0000001
        self.assertEqual(_closed_trips(p),[])
        p=self.chain()
        p['q7'][-1][0]=1.
        self.assertEqual(_closed_trips(p),[])

    def test_idle_or_single_bead(self):
        p=self.chain()
        for e in p['events']:
            if e['phase']=='glue':e['phase']='air'
        self.assertEqual(_closed_trips(p),[])
        p['events'][4]['phase']='glue'
        self.assertEqual(_closed_trips(p),[])

    def test_same_gate_and_no_bead_split(self):
        p=self.chain()
        for i in [0,3,4,6,7]:p['q7'][i]=[1.]
        self.assertTrue(_closed_trips(p))
        p['events']=[dict(p['events'][1],start=0.,end=7.)]
        self.assertEqual(_closed_trips(p),[])

    def test_incomplete_and_unreviewed_fleets(self):
        for passed,pending,budget in [(False,[],5),(True,['unset'],5),(True,[],0)]:
            f=dict(paths={'x':self.chain(),'y':self.chain(4.)},pending=pending,report=dict(passed=passed))
            self.assertIs(f,reorder_and_reserve(f,None,None,speed_ok=None,screen_pose=None,
                                               screen_distance=None,limit=budget))

    def test_fleet_launch_and_dense_rejection(self):
        f=dict(paths={'x':self.chain(),'y':self.chain(4.)},pending=[],report=dict(passed=True))
        orig=deepcopy(f)
        pose=lambda r,q:float(q[0])
        options=dict(speed_ok=lambda *args:True,screen_pose=pose,screen_distance=lambda a,b:.1,limit=4)
        self.assertIs(f,reorder_and_reserve(f,pose,lambda a,b:.0,**options))
        # Narrow contact missed by coarse samples must still veto the trial.
        self.assertIs(f,reorder_and_reserve(f,pose,lambda a,b:0. if any(.018<z<.033 for z in (a,b)) else .1,**options))
        result=reorder_and_reserve(f,pose,lambda a,b:.1,**options)
        self.assertTrue(result['report']['passed'])
        self.assertAlmostEqual(result['report']['makespan_s'],7.)
        self.assertEqual(result['visit_order']['saved_s'],4.)
        self.assertEqual(f,orig)

