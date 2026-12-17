import unittest
from glueplan.window_extension import extend_overlap


def path(times,q,phases):
    return dict(time_s=times,q7=[[x] for x in q],events=[
        dict(phase=k,tool='t',start=a,end=b) for k,a,b in zip(phases,times,times[1:])])


class Extension(unittest.TestCase):
    def test_first_window_with_different_fleet_sizes_and_rail_speeds(self):
        from glueplan.solo_timing import air_duration
        import numpy as np
        class Arm:
            def point_and_jacobian(self,q):
                return None,None,np.eye(3,7)
        for size in (2,3,4,6):
            for span,speed,expected in ((.8,1.,1.),(3.2,1.,0.),(3.2,2.,1.)):
                with self.subTest(size=size,span=span,speed=speed):
                    p=path([0,1,2,6,7],[0,0,0,span,span],['air','glue','air','glue'])
                    paths={'lead':p}
                    for i in range(size-1):
                        paths[str(i)]=path([0,3,4,7],[0,0,0,0],['hold','glue','hold'])
                    for z in paths.values():
                        z['q7']=[q+[0.]*6 for q in z['q7']]
                    def ok(r,t,x,y,dt,limit):
                        return (0<=x[0]<=span and 0<=y[0]<=span and abs(y[0]-x[0])<=speed*dt)
                    dur=air_duration({('lead','t'):Arm()},speed,[1.]*6,10.,ok,min_edge_s=.005)
                    fleet=dict(paths=paths,report=dict(passed=True,makespan_s=7.))
                    out=extend_overlap(fleet,dur,lambda r,q:r,lambda x,y:1.)
                    if not expected:
                        self.assertIs(out,fleet)
                        continue
                    self.assertAlmostEqual(out['window_extension']['after_s'],expected)
                    self.assertEqual(out['window_extension']['before_s'],0.)
                    self.assertEqual(out['report']['makespan_s'],7.)
                    self.assertEqual(len(out['report']['checks']),size*(size-1)//2)
                    self.assertEqual(out['paths']['lead']['q7'],p['q7'])
                    self.assertEqual(out['paths']['lead']['time_s'],[0.,3.,4.,6.,7.])
                    self.assertEqual(p['time_s'],[0,1,2,6,7])
                    self.assertIs(extend_overlap(fleet,dur,lambda r,q:r,lambda x,y:0.),fleet)

    def setUp(self):
        self.a=path([0,2,3,5,6],[0,1,2,3,4],['air','glue','air','glue'])
        self.b=path([0,4,8,9],[10,10,11,11],['wait','glue','wait'])
        self.fleet=dict(paths=dict(first=self.a,other=self.b),report=dict(passed=True,makespan_s=9))

    def solve(self,clear=True,dt=1):
        return extend_overlap(self.fleet,lambda *args:dt,lambda r,q:q[0],
                              lambda a,b:abs(a-b) if clear else 0.)

    def test_extra_window_and_fixed_end(self):
        out=self.solve()
        self.assertEqual(out['paths']['first']['time_s'],[0,3,4,5,6])
        self.assertEqual(out['report']['makespan_s'],9)
        self.assertEqual(out['window_extension']['after_s'],2)
        self.assertEqual(out['window_extension']['before_s'],1)
        self.assertEqual(self.a['time_s'],[0,2,3,5,6])
        self.assertEqual(self.b['time_s'],[0,4,8,9])

    def test_protected_hold_and_conflict(self):
        self.assertIs(self.solve(False),self.fleet)
        self.b['events'][0]['task']='locked'
        self.assertIs(self.solve(),self.fleet)
        self.b['events'][0]['task']=None
        self.b['events'][2]['phase']='hold'
        self.assertIs(self.solve(),self.fleet)

    def test_bad_or_missing_speed_gain(self):
        with self.assertRaises(ValueError):self.solve(dt=-1)
        self.assertIs(self.solve(dt=2),self.fleet)
        self.fleet['pending']=['x']
        self.assertIs(self.solve(),self.fleet)


class ReleaseWaitTests(unittest.TestCase):
    def setUp(self):
        from glueplan.fleet_repair import check_peers
        from glueplan.fleet_launch import delayed
        def arm(name,start,stop,end):
            p=path([0.,start,stop,end],[0.,start,stop,end],['air','glue','exit'])
            for e in p['events']:
                e['task']=name
            p['q7']=[q*7 for q in p['q7']]
            return p
        a=arm('short',1.,2.,4.)
        a['time_s'].insert(3,3.)
        a['q7'].insert(3,[3.]*7)
        paths={'A':delayed(a,4.),'B':arm('long',2.,3.,8.)}
        self.pose=lambda r,q:q[0]
        self.clear=lambda a,b:.05
        self.fleet=dict(paths=paths,pending=[],report=check_peers(paths,self.pose,self.clear))
        self.log=[]

    def run_case(self,distance,forecast=None):
        from glueplan.window_extension import redistribute_launch
        return redistribute_launch(self.fleet,self.pose,distance,forecast,limit=8,progress=self.log.append)

    def test_earlier_departure_keeps_commands_and_dose(self):
        result=self.run_case(self.clear)
        self.assertEqual(result['release_window']['hold_s'],0.)
        self.assertEqual(result['execution_metrics']['simultaneous_all_s'],1.)
        self.assertEqual(result['paths']['A']['q7'],self.fleet['paths']['A']['q7'])
        self.assertEqual(result['paths']['A']['time_s'][1],1.)
        self.assertEqual(self.fleet['paths']['A']['time_s'][1],4.)
        self.assertEqual(result['report']['makespan_s'],8.)

    def test_best_launch_reports_selected_overlap(self):
        peer=self.fleet['paths']['B']
        peer['time_s'][1:3]=[1.5,2.5]
        peer['events'][0]['end']=peer['events'][1]['start']=1.5
        peer['events'][1]['end']=peer['events'][2]['start']=2.5
        result=self.run_case(self.clear)
        self.assertAlmostEqual(result['release_window']['early_s'],3.5)
        self.assertAlmostEqual(result['release_window']['full_s'],1.)
        self.assertAlmostEqual(self.log[-1]['full_s'],result['execution_metrics']['simultaneous_all_s'])

    def test_conflict_after_glue_reassigns_stationary_wait(self):
        from glueplan.fleet_export import transitions
        calls=[]
        def forecast(paths,pair,when):
            calls.append((pair,when))
            return 0. if any(e['phase']=='wait' and e['start']==4. for e in paths['A']['events']) else .8
        def distance(a,b):
            return 0. if 4.2<b<4.9 and a>3.15 else .05
        result=self.run_case(distance,forecast)
        self.assertTrue(calls)
        self.assertTrue(result['report']['passed'])
        self.assertEqual(result['execution_metrics']['simultaneous_all_s'],1.)
        self.assertEqual(result['release_window']['hold_s'],3.)
        self.assertEqual(result['release_window']['hold_start_s'],4.)
        p=result['paths']['A']
        self.assertEqual(p['time_s'][-1],8.)
        self.assertEqual(p['q7'][4],p['q7'][5])
        codes=[e['event_code'] for e in transitions('A',p,'t')]
        self.assertEqual(codes.count('DISPENSE_ON'),1)
        self.assertEqual(codes.count('DISPENSE_OFF'),1)
        self.assertEqual(codes.count('TASK_COMPLETE'),1)

    def test_conflicting_overlap_or_reserved_wait_is_retained(self):
        self.assertIs(self.run_case(lambda a,b:0. if 2.1<b<2.9 and a>1. else .02),self.fleet)
        self.fleet['paths']['A']['events'][0]['task']='reserved'
        self.assertIs(self.run_case(self.clear),self.fleet)

    def test_dense_check_catches_gap_between_screening_points(self):
        self.assertIs(self.run_case(lambda a,b:0. if 2.041<b<2.059 and a>1. else .02),self.fleet)

    def test_incomplete_fleet_cannot_release(self):
        self.fleet['pending']=['unresolved']
        self.assertIs(self.run_case(self.clear),self.fleet)

    def test_extra_robot_with_no_dose_cannot_contribute_overlap(self):
        self.fleet['paths']['C']=dict(time_s=[0.,8.],q7=[[0.]*7]*2,
            events=[dict(phase='hold',task=None,tool=None,start=0.,end=8.)])
        self.assertIs(self.run_case(self.clear),self.fleet)
