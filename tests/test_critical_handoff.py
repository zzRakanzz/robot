"""Cross-zone ownership changes must survive a complete timeline review."""
import unittest
from copy import deepcopy
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from glueplan.fleet_export import transitions
from glueplan.receiver_balance import (_opportunities, _handoff_seeds,
    _relaunch_transfer, share_critical_work)
from glueplan.loop_exchange import moving_paths


def trajectory(times, q, phases):
    return dict(time_s=times, q7=[[x,0,0,0,0,0,0] for x in q], events=[
        dict(start=a,end=b,phase=k,task=job,tool="outlet")
        for a,b,(k,job) in zip(times,times[1:],phases)])


class CriticalHandoff(unittest.TestCase):
    def setUp(self):
        self.a=trajectory([0.,1.,3.,6.,7.,8.],[0.,1.,2.,1.,2.,0.],
                  [('air','P'),('glue','P'),('air','Q'),('glue','Q'),('exit','Q')])
        self.b=trajectory([0.,3.,4.,5.,6.],[10.,10.,11.,12.,10.],
                  [('wait',None),('air','M'),('glue','M'),('exit','M')])
        self.before=dict(paths={'one':self.a,'two':self.b},pending=[],
                         visit_order={'kept':1},report={'passed':True})
        self.short=trajectory([0.,4.,5.,6.],[0.,1.,2.,0.],
                       [('air','Q'),('glue','Q'),('exit','Q')])
        self.skip=dict(path=self.short,saved_s=2.,min_bound_m=.0012)
        trip=trajectory([0.,.2,.7,1.],[10.,9.,8.,10.],
                         [('air','P'),('glue','P'),('exit','P')])
        self.rec=dict(trip=trip,anchor=1,samples=120)
        self.pose=lambda r,q: q[0]
        self.distance=lambda a,b: abs(a-b)
    def transfer(self,precise):
        return _relaunch_transfer(self.before,'one','two',self.a['events'][1],self.skip,
                   self.rec,self.pose,precise,self.pose,self.distance,None,8,None,None)

    def test_joint_restart_and_unchanged_assignments_outside_move(self):
        old=deepcopy(self.before)
        out=self.transfer(self.distance)
        self.assertIsNot(out,self.before)
        self.assertLess(out['execution_metrics']['makespan_s'],8.)
        self.assertTrue(out['report']['passed'])
        self.assertEqual(out['visit_order'],old['visit_order'])
        self.assertEqual(self.before,old)
        self.assertEqual(len(out['report']['checks']),1)
        self.assertEqual([(e['seam_id'],e['robot_id']) for e in out['scheduled_assignments']],
                         [('Q','one'),('P','two'),('M','two')])
        ev=transitions('two',out['paths']['two'],'outlet')
        self.assertEqual([e['seam_id']for e in ev if e['event_code']=='DISPENSE_ON'],['P','M'])
        move,=out['receiver_transfers']
        self.assertGreaterEqual(move['added_s'],2.)
        self.assertAlmostEqual(move['saved_s'],8.-out['report']['makespan_s'])
        self.assertAlmostEqual(next(row['dispense_s']for row in out['scheduled_assignments']
                                    if row['seam_id']=='P'),2.)
        self.assertEqual(len(move['reservations']['starts_s']),2)

    def test_peer_conflict_prevents_commit(self):
        self.assertIs(self.transfer(lambda a,b:0.),self.before)

    def test_new_bottleneck_does_not_replace_schedule(self):
        self.rec['trip']['time_s'][-1]=12.
        self.rec['trip']['events'][-1]['end']=12.
        self.assertIs(self.transfer(self.distance),self.before)

    def test_dry_pause_with_motion_is_invalid(self):
        self.b['q7'][1][0]+=.1
        with self.assertRaisesRegex(ValueError,'wait contains motion'):
            moving_paths({'worker':self.b})

    def test_required_and_free_wait_are_distinct(self):
        self.b['events'][0]['task']='M'
        self.assertEqual(moving_paths({'x':self.b})['x'],self.b)

    def test_outlet_diversity_and_indirect_endpoints(self):
        seeds=[dict(robot='b',tool=t,score=s)for t,s in [('T',.12),('T',.14),('S',.17),('Z',.1)]]
        with patch('glueplan.route_recovery.probe_entry',
                   side_effect=[dict(stage=k)for k in ['endpoint','candidate','endpoint','blocked']]):
            result=list(_handoff_seeds(self.b,[],{('b',t):None for t in 'TSZ'},seeds,None))
        self.assertEqual(result,[seeds[1],seeds[2],seeds[0]])

    def test_busy_seed_can_enter_new_joint_schedule(self):
        self.b['events'][0]['phase']='air'
        self.b['events'][0]['end']=self.b['events'][1]['start']=.5
        self.b['time_s'][1]=.5
        self.b['events'][1]['end']=self.b['events'][2]['start']=1.
        self.b['time_s'][2]=1.
        base=np.eye(4);base[1,3]=1
        arms={(r,'outlet'):SimpleNamespace(base_zero=base)for r in self.before['paths']}
        hints={'P':[dict(score=.01,index=2)],'Q':[dict(score=.1,index=3)]}
        with patch('glueplan.receiver_balance.local_entry_pools',return_value=hints):
            pick=lambda mode:[v[2]for v in _opportunities(self.before['paths'],{'P':[],'Q':[]},
                         arms,0.,[1.],flexible=mode)]
            self.assertEqual(pick(False),['Q','P'])
            self.assertEqual(pick(True),['P','Q'])

    def test_pending_or_unverified_is_not_optimized(self):
        for args in [dict(pending=['X']),dict(report=dict(passed=False))]:
            fleet=dict(self.before,**args)
            self.assertIs(share_critical_work(fleet,{}, {},None,None,None,None,None,
                          centre_y=0.,speeds=[],limit=3,screen_pose=None,
                          screen_distance=None,screen_bounds=None),fleet)

    def test_task_origin_and_latest_owner_are_both_visible(self):
        from glueplan.fleet_export import recovery_rows
        result=self.transfer(self.distance)
        result.update(launch_owners={'P':'one','Q':'one','M':'two'},attempts=[])
        rows={x['seam_id']:x for x in recovery_rows(result,result['scheduled_assignments'],'h')}
        p=rows['P']
        self.assertEqual((p['launch_robot'],p['last_transfer_from'],p['robot_id']),('one','one','two'))
        self.assertTrue(p['joint_relaunch'])
        self.assertEqual(p['transfer_count'],1)
        self.assertGreater(p['last_transfer_saved_s'],0.)
        self.assertIsNone(rows['M']['last_transfer_saved_s'])
        self.assertFalse(rows['Q']['joint_relaunch'])
