import unittest
import numpy as np
from types import SimpleNamespace
from glueplan.connection_review import review_connections


class Review(unittest.TestCase):
    def setUp(self):
        self.arm=SimpleNamespace(axis_bounds=np.array([[-1.,1.]]*7))
        self.arms={('R',t):self.arm for t in ['t','u']}
        self.path=dict(robot_id='R',proposal_id='p',q7=[[q]+[0.]*6 for q in [0.,.008,.016]],
            time_s=[0.,.05,.1],tool_symbols=['t','u','u'],glue_on=[False]*3)
    def run_check(self,gap=lambda *args:.002, timing=lambda *args:True):
        return review_connections([self.path],self.arms,timing,gap)
    def test_match_only_same_station_motion_and_limits(self):
        from glueplan.fleet_evidence import match_connections
        case=dict(pending_connections=['p'],joint_verified=False)
        limits=dict(margin_m=.001,speed=1.)
        rec=review_connections([self.path],self.arms,lambda *a:True,lambda *a:.002,
                               station_identity='A',constraints=limits)
        verified=match_connections(case,[self.path],'A',limits,rec)
        self.assertFalse(verified['joint_verified'])
        self.assertEqual(verified['pending_connections'],[])
        self.assertEqual(case['pending_connections'],['p'])
        for station,params in [('B',limits),('A',dict(limits,speed=.9))]:
            with self.assertRaises(ValueError):
                match_connections(case,[self.path],station,params,rec)
        self.path['q7'][1][0]=.01
        with self.assertRaises(ValueError):
            match_connections(case,[self.path],'A',limits,rec)

    def test_long_transfer_reports_samples_separately_from_acceptance(self):
        path=dict(self.path,time_s=[0.,4.,8.],source_task_id='a',target_task_id='b')
        rows=[]
        evidence=review_connections([path],self.arms,lambda *a:True,lambda *a:.02,
                                    on_samples=rows.append)
        self.assertEqual([r['completed'] for r in rows],[0,128,256,322])
        self.assertEqual(rows[-1]['total'],evidence['records'][0]['samples'])
        self.assertEqual(rows[-1]['source_task_id'],'a')
        self.assertNotIn('static_pass',rows[-1])
        rows.clear()
        failed=review_connections([path],self.arms,lambda *a:True,lambda r,t,q:.02 if t=='t' else 0.,
                                  on_samples=rows.append)
        self.assertEqual([r['completed'] for r in rows],[0,128])
        self.assertFalse(failed['records'][0]['static_pass'])

    def test_crossing(self):
        result=self.run_check(lambda r,t,q:abs(q[0]-.012))
        row=result['records'][0]
        self.assertFalse(row['static_pass'])
        self.assertEqual(row['failure']['tool'],'u')
        self.assertAlmostEqual(row['failure']['time_s'],.075)
    def test_timing_before_geometry(self):
        result=self.run_check(lambda *args:self.fail(),lambda *args:False)
        self.assertEqual(result['records'][0]['failure']['kind'],'timing')
    def test_invalid_gun(self):
        self.path['glue_on'][1]=True
        with self.assertRaises(ValueError):
            self.run_check()
    def test_axis(self):
        self.path['q7'][1][0]=1.001
        self.assertEqual(self.run_check()['records'][0]['failure']['kind'],'axis')
    def test_pair_check_still_required(self):
        result=self.run_check()
        self.assertEqual(result['passed'],1)
        self.assertEqual(result['unique_samples'],6)
        self.assertFalse(result['joint_verified'])
    def test_recheck_when_geometry_changes(self):
        self.assertEqual(self.run_check()['passed'],1)
        self.assertEqual(self.run_check(lambda *args:.0009)['passed'],0)


class ConnectionGapRecovery(unittest.TestCase):
    def setUp(self):
        self.arms={('R',t):SimpleNamespace(axis_bounds=np.array([[-1.,1.]]*7)) for t in ['a','b']}
        self.x=[-.002]+[0.]*6
        self.y=[ .002]+[0.]*6
        self.path=dict(robot_id='R',proposal_id='out',q7=[self.x,self.y],
                       time_s=[0.,.02],tool_symbols=['a','a'],glue_on=[False]*2,
                       nozzle_selection_events=[],current_connection_verified=False)
        self.reverse=dict(self.path,proposal_id='back',q7=[self.y,self.x],tool_symbols=['b','b'])

    @staticmethod
    def gap(r,t,q):
        return .0 if abs(q[0])<.0002 and abs(q[1])<.00008 else .002

    def run_repair(self,paths,clearance,speed=lambda *a:True,limit=3):
        from glueplan.connection_review import repair_connection_gaps
        original=review_connections(paths,self.arms,speed,clearance)
        return repair_connection_gaps(paths,original['records'],self.arms,speed,clearance,limit=limit)

    def test_share_reverse_but_recheck_outlet(self):
        paths,rows,changes=self.run_repair([self.path,self.reverse],self.gap)
        self.assertTrue(all(r['static_pass'] and not r['joint_verified'] for r in rows))
        self.assertTrue(changes[1]['adjustments'][0]['reused_hint'])
        self.assertEqual(paths[0]['q7'],paths[1]['q7'][::-1])
        self.assertEqual(paths[0]['time_s'],[0.,.01,.02])
        self.assertEqual(paths[1]['tool_symbols'],['b']*3)
        self.assertFalse(any(paths[0]['glue_on']))
        self.assertEqual(len(self.path['q7']),2)
        def other(r,t,q):
            if t=='b' and abs(q[0])<.0006:
                return 0.
            return self.gap(r,t,q)
        paths,rows,changes=self.run_repair([self.path,self.reverse],other)
        self.assertTrue(rows[0]['static_pass'])
        self.assertFalse(rows[1]['static_pass'])
        self.assertIs(paths[1],self.reverse)

    def test_unrepairable_or_endpoint_preserve_failure(self):
        for gap in [lambda *a:0.,lambda r,t,q:0. if abs(q[0])<.0017 else .01]:
            paths,rows,changes=self.run_repair([self.path],gap)
            self.assertIs(paths[0],self.path)
            self.assertFalse(rows[0]['static_pass'])
            self.assertFalse(changes)

    def test_speed_and_zero_budget(self):
        for speed,limit in [(lambda r,t,x,y,dt:dt>=.02,3),(lambda *a:True,0)]:
            paths,rows,changes=self.run_repair([self.path],self.gap,speed,limit)
            self.assertFalse(changes)
            self.assertFalse(rows[0]['static_pass'])

    def test_reject_later_failure_and_recheck_proposal(self):
        path=dict(self.path,q7=[self.x,self.y,[.003]+[0.]*6],time_s=[0.,.02,.03],
                  tool_symbols=['a','a','a'],glue_on=[False]*3)
        def second(r,t,q):
            return self.gap(r,t,q) if q[0]<.003 else 0.
        new,rows,changes=self.run_repair([path],second)
        self.assertFalse(changes)
        self.assertFalse(rows[0]['static_pass'])
        self.assertIs(new[0],path)

    def test_repaired_evidence_bound_to_new_commands(self):
        from glueplan.fleet_evidence import connection_scope,match_connections
        paths,rows,changes=self.run_repair([self.path],self.gap)
        limits=dict(margin_m=.001)
        receipt=dict(records=rows,scope=connection_scope('test',paths,limits))
        with self.assertRaises(ValueError):
            match_connections(dict(pending_connections=['out']),[self.path],'test',limits,receipt)
        checked=match_connections(dict(pending_connections=['out']),paths,'test',limits,receipt)
        self.assertEqual(checked['pending_connections'],[])
        self.assertFalse(checked['joint_verified'])
