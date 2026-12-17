import unittest
from copy import deepcopy
from glueplan.fleet_repair import _shared_park_trip, retry_peer_conflicts
from glueplan.insertions import _check_clock

def motion(times, positions, labels):
    return dict(q7=[[x] for x in positions],time_s=times,
        events=[dict(start=a,end=b,phase=p,task=t,tool='tip') for a,b,p,t in labels])

def setup():
    base=motion([0,20,21,22,23,24],[0,0,5,4,1,0],
        [(0,20,'wait',None),(20,21,'air','a'),(21,22,'glue','a'),(22,24,'exit','a')])
    def out(k,z):
        return motion([0,1,2,3,4,5],[1,2,z,z+1,2,1],
            [(0,2,'air',k),(2,3,'glue',k),(3,5,'exit',k)])
    return base,out('b',3),out('c',6)

class PairedRecovery(unittest.TestCase):
    def test_common_dry_branch_only(self):
        base,A,B=setup()
        original=deepcopy((base,A,B))
        merged,saved=_shared_park_trip(base,[A,B])
        _check_clock(merged)
        self.assertEqual((base,A,B),original)
        self.assertEqual(saved,2)
        self.assertEqual(merged['q7'],[[i] for i in [0,1,2,3,4,2,6,7,2,1,0]])
        self.assertEqual(merged['time_s'],list(range(11)))
        self.assertEqual([(e['task'],e['start'],e['end']) for e in merged['events']
                          if e['phase']=='glue'],[('b',3,4),('c',6,7)])

    def test_cannot_join_across_incompatible_events(self):
        for change in ('duplicate','tool','tiny_gap','not_closed','no_slack','no_return'):
            base,A,B=setup()
            if change=='duplicate':B=A
            if change=='tool':B['events'][1]['tool']='other'
            if change=='tiny_gap':B['q7'][1][0]+=1e-8
            if change=='not_closed':B['q7'][-1]=[0]
            if change=='no_slack':
                base['time_s']=[0,3,4,5,6,7]
                for e in base['events']:
                    e.update(start=max(0,e['start']-17),end=e['end']-17)
            if change=='no_return':base['q7'][-2]=[7]
            self.assertIsNone(_shared_park_trip(base,[A,B]),change)

    def test_reenter_from_wait_and_verify(self):
        base,A,B=setup()
        peer=motion([0,24],[20,20],[(0,24,'wait',None)])
        fleet=dict(paths={'x':base,'y':peer},pending=['b','c','d'])
        rejected=[dict(robot='x',stage='static_pass',trip=v) for v in [A,B]]
        ret=retry_peer_conflicts(fleet,rejected,lambda r,q:q[0],lambda a,b:abs(b-a))
        self.assertEqual(ret['pending'],['d'])
        self.assertTrue(ret['report']['passed'])
        self.assertEqual(ret['report']['makespan_s'],24.)
        self.assertEqual(ret['peer_retry']['accepted'][0]['shared_dry_s'],2.)
        self.assertEqual(fleet['pending'],['b','c','d'])

    def test_peer_contact_never_accepted(self):
        base,A,B=setup()
        peer=motion([0,24],[6.5,6.5],[(0,24,'wait',None)])
        fleet=dict(paths={'x':base,'y':peer},pending=['b','c'])
        rejected=[dict(robot='x',stage='static_pass',trip=v) for v in [A,B]]
        ret=retry_peer_conflicts(fleet,rejected,lambda r,q:q[0],lambda a,b:abs(b-a))
        self.assertIn('c',ret['pending'])
        self.assertFalse(any('shared_dry_s' in v for v in ret['peer_retry']['accepted']))

    def test_mixed_outlets_require_rigid_mount_and_closed_valve(self):
        import numpy as np
        from types import SimpleNamespace
        from glueplan.fleet_repair import _park_groups
        from glueplan.fleet_export import transitions
        base,A,B=setup()
        for e in B['events']: e['tool']='side'
        arms={('x','tip'):SimpleNamespace(mount=np.eye(4)),
              ('x','side'):SimpleNamespace(mount=np.eye(4))}
        self.assertFalse(list(_park_groups(base,[A,B],'x',None,8)))
        arms['x','side'].mount[0,3]=.1
        self.assertFalse(list(_park_groups(base,[A,B],'x',arms,8)))
        arms['x','side'].mount[0,3]=0.
        path,saved=next(_park_groups(base,[A,B],'x',arms,8))
        self.assertEqual(saved,2.)
        events=transitions('x',path,'tip')
        self.assertEqual([r['tool_symbol'] for r in events if r['event_code']=='DISPENSE_ON'],['tip','side'])
        self.assertEqual([r['glue_on'] for r in events if r['event_code']=='NOZZLE_SELECT'],[False,False])

    def test_three_strokes_preserve_all_glue_motion(self):
        base,A,B=setup()
        C=deepcopy(B)
        for e in C['events']:e['task']='c2'
        group,saved=_shared_park_trip(base,[A,B,C])
        _check_clock(group)
        self.assertEqual(saved,4)
        self.assertEqual([v['task'] for v in group['events'] if v['phase']=='glue'],['b','c','c2'])
        self.assertEqual(group['q7'][0],group['q7'][-1])
