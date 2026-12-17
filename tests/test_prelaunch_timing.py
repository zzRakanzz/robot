import unittest
from glueplan.fleet_launch import retime_chains,reserve_with_returns

def fixture():
    def path(x):
        return dict(time_s=[0.,2.,3.],q7=[[x]+[0.]*6 for _ in range(3)],
                    events=[dict(phase='air',start=0.,end=2.,task='a',tool='t'),
                            dict(phase='glue',start=2.,end=3.,task='a',tool='t')])
    return dict(paths={'a':path(0.),'b':path(1.)},pending_connections=[],
                source_selections=[dict(robot_id=r,time_s=2.) for r in 'ab'])

class Prelaunch(unittest.TestCase):
    def test_switches_and_idle(self):
        chains=fixture()
        chains['paths']['idle']=dict(time_s=[0.,3.],q7=[[0.]*7]*2,
            events=[dict(phase='hold',start=0.,end=3.,tool=None,task=None)])
        updated=retime_chains(chains,lambda r,*_:1. if r=='a' else .5)
        self.assertEqual([e['time_s'] for e in updated['source_selections']],[1.,.5])
        self.assertEqual(updated['paths']['idle']['time_s'],[0.,2.])
        self.assertEqual(chains['paths']['a']['time_s'],[0.,2.,3.])
        self.assertEqual(updated['paths']['b']['time_s'],[0.,.5,1.5])
        self.assertFalse(updated['joint_verified'])

    def test_new_conflict_retains_original(self):
        chains=fixture()
        for r,p in chains['paths'].items():
            p['q7'][1][1]=p['q7'][2][1]=1.
        def run(distance):
            return reserve_with_returns(chains,lambda r,q:q,distance,lambda *x:None,
                lambda *x:.05,step_s=.5,max_trials=1,progress=lambda x:None,
                edge_duration=lambda r,*args:1. if r=='a' else .5)
        ok=run(lambda a,b:.05)
        self.assertTrue(ok['joint_verified'])
        self.assertEqual(ok['report']['makespan_s'],2.)
        failed=run(lambda a,b:0. if abs(a[1]-b[1])>.3 else .05)
        self.assertTrue(failed['joint_verified'])
        self.assertFalse(failed['return_comparison']['accepted'])
        self.assertEqual(failed['report']['makespan_s'],3.)

    def test_short_dry_edges_only_when_certified(self):
        import numpy as np
        from glueplan.solo_timing import air_duration
        class Arm:
            def point_and_jacobian(self,q):
                return None,None,np.eye(3,7),None
        x=fixture()
        for p in x['paths'].values():
            p.update(time_s=[0.,.04,1.04])
            p['events'][0]['end']=.04
            p['events'][1].update(start=.04,end=1.04)
            p['q7'][1][1]=p['q7'][2][1]=.01
        for row in x['source_selections']:
            row['time_s']=.04
        def permit(r,t,q0,q1,dt,limit):
            return r=='a' and .01<=dt<=.04
        duration=air_duration({(r,'t'):Arm() for r in x['paths']},
                              1.,np.ones(6),1.,permit,min_edge_s=.005)
        after=retime_chains(x,duration)
        self.assertAlmostEqual(after['paths']['a']['time_s'][1],.0104)
        self.assertEqual(after['paths']['b']['time_s'],[0.,.04,1.04])
        for row in after['source_selections']:
            p=after['paths'][row['robot_id']]
            self.assertEqual(row['time_s'],p['events'][1]['start'])
            self.assertAlmostEqual(p['events'][1]['end']-row['time_s'],1.)
            self.assertEqual(p['q7'],x['paths'][row['robot_id']]['q7'])
