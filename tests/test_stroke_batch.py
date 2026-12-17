import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from glueplan.fleet_repair import recover_missing
from glueplan.fleet_export import transitions
from glueplan.station_fleet import _resume_recovery, _save_recovery
from glueplan.wrist_reservation import recover_strokes


class RailArm:
    """Station fixture: slider gives X, zero-pivot wrist carries a point."""
    pivots = np.zeros((6, 3))
    axes = np.array([[0,0,1],[0,1,0],[0,1,0],[1,0,0],[0,1,0],[1,0,0]])
    axis_bounds = np.array([[-.1, .1]] + [[-.2,.2]] * 6)
    physical_tip = np.array([0.,0.,-.05])
    spray_axis = np.array([0.,0.,1.])
    virtual_extension_m = .05
    mount = base_zero = np.eye(4)
    rail_sign = 1.

    def process_point(self, q):
        p = np.array([q[0],0.,0.])
        return p, self.spray_axis, p + self.physical_tip

    def point_and_jacobian(self, q):
        p, d, _ = self.process_point(q)
        J = np.zeros((3,7))
        J[0,0] = 1.
        return p, d, J, np.zeros_like(J)


def q(x):
    return [x] + [0.] * 6


def route(k):
    return dict(time_s=[0., .1, .2, .3], q7=list(map(q, [0.,.01,.02,0.])),
                events=[dict(task=k, tool='tip', phase=p, start=a, end=b)
                        for p,a,b in [('air',0.,.1),('glue',.1,.2),('exit',.2,.3)]])


class StrokeBatch(unittest.TestCase):
    def setUp(self):
        self.paths = {'left':route('L'), 'right':route('R')}
        self.curves = {k:[[.01,0.,0.],[.02,0.,0.]] for k in ['L','R']}
        self.allow = {'L':['left'],'R':['right']}
        self.arms = {(r,'tip'):RailArm() for r in self.paths}
        self.traces = []
        for k,r,x in [('new-a','left',.03),('new-b','left',.05),('new-c','right',.04)]:
            self.curves[k] = [[x,0.,0.],[x+.005,0.,0.]]
            self.allow[k] = [r]
            self.traces.append(dict(task=k,robot=r,tool='tip',
                process=dict(q7=[q(x),q(x+.005)],source_u=[0.,1.])))
        self.pose = lambda r,x:float(x[0])
        self.distance = lambda a,b:1.
        self.clearance = lambda r,t,x:1.
        self.duration = lambda r,t,x,y,on:.1
        self.saved = []

    def recover(self, paths, pending, traces):
        return recover_strokes(paths,pending,traces,self.arms,self.allow,np.ones(7),
            self.clearance,self.duration,air_speed=1.,speed_ok=lambda *args:True,
            pose=self.pose,distance=self.distance,limit=4)

    def test_batch_checkpoint_and_resume(self):
        modes = [dict(task_id=x['task'], robot_id=x['robot'],tool_symbol=x['tool'],
                      current_numeric_pass=True,body_self_verified=True,mode_id=x['task'],
                      process=x['process']) for x in self.traces]
        def solve(paths,state=None):
            return recover_missing(paths,self.curves,self.arms,self.clearance,self.duration,
                self.pose,self.distance,allowed_waits=lambda r,p:[],allowed_owners=self.allow,
                axis_speeds=np.ones(7),max_trials=4,process_modes=modes,on_accept=self.saved.append,
                stroke_repair=self.recover if not state else lambda *a:self.fail('replayed'),
                search_state=state)
        result=solve(self.paths)
        self.assertEqual(result['pending'],[])
        self.assertEqual(len(self.saved),1)
        self.assertTrue(self.saved[0]['search_state']['stroke_done'])
        self.assertEqual(len(result['attempts']),3)
        for r,p in result['paths'].items():
            ev=transitions(r,p,'tip')
            for code in ('DISPENSE_ON','DISPENSE_OFF','TASK_COMPLETE'):
                self.assertCountEqual([e['seam_id'] for e in ev if e['event_code']==code],
                    [k for k,owners in self.allow.items() if r in owners])
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'progress.json'
            _save_recovery(f,'K',self.saved[0])
            state=_resume_recovery(f,'K',dict(paths=self.paths),self.curves,self.pose,self.distance)
            resumed=solve(state['paths'],state['search_state'])
        self.assertEqual(resumed['paths'],result['paths'])

    def test_skip_forbidden_owner_and_repeated_trace(self):
        self.allow['new-a']=['right']
        result=self.recover(self.paths,self.curves,self.traces*2)
        self.assertEqual(set(result['selected']),{'new-b','new-c'})
        self.assertTrue(result['schedule']['report']['passed'])

    def test_static_rejection(self):
        self.clearance=lambda r,t,x:0. if x[0]>.022 else 1.
        self.assertIsNone(self.recover(self.paths,self.curves,self.traces))

    def test_peer_rejection(self):
        self.distance=lambda a,b:0.
        before=json.dumps(self.paths)
        result=self.recover(self.paths,self.curves,self.traces)
        self.assertIsNone(result['schedule'])
        self.assertEqual(before,json.dumps(self.paths))

    def test_reject_outside_rail_or_wrong_reference(self):
        self.traces[0]['process']['q7'][1][0]=.2
        self.curves['new-b'][0][0]=.08
        result=self.recover(self.paths,self.curves,self.traces)
        self.assertEqual(set(result['selected']),{'new-c'})

if __name__=='__main__':
    unittest.main()
