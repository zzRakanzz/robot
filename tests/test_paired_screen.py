"""Counterexamples are tied to current states, never to a task or a score alone."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys, unittest
import glueplan
from test_paired_windows import internal_wait

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from sdk_paired_windows import paired_windows,screen_paired_windows,ranked_conflict
    from shared_route_common_time import _state

class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys,'path',[str(B),*sys.path]))
        ex,replay=internal_wait(3)
        self.p=paired_windows(ex,completion_bound_s=11.,maximum_seeds=1)[0]
        self.clock=replay(self.p)
        chains={}
        for r,c in self.clock['command_chains'].items():
            starts=[e for e in c['original_clock_nodes']if e['event_code']=='DISPENSE_START']
            chains[r]=[dict(task_id=e['seam_id'],mode_id=e['owner_id'],tool_symbol=e['tool_symbol'],
                process=dict(time_s=[7.,8.],q7=[e['q7'],next(x['q7']for x in c['original_clock_nodes']
                    if x['owner_id']==e['owner_id'] and x['event_code']=='DISPENSE_END')]))for e in starts]
        self.components=dict(robot_chains=chains)

    def test_only_one_candidate_rejected_and_later_checks_use_actual_state(self):
        seen=[]
        def oracle(a,x,b,y):
            for r,st in ((a,x),(b,y)):
                self.assertTrue(st['glue_on'])
                self.assertEqual(st['phase'],'process')
            return dict(status='conflict' if len(seen)==1 else 'clear')
        survivor=deepcopy(self.p)
        out,stats=screen_paired_windows(self.components,[self.p,survivor],oracle,on_record=seen.append)
        self.assertEqual(len(out),1)
        self.assertIs(out[0],survivor)
        self.assertEqual(stats['conflicts'],1)
        self.assertFalse(stats['joint_verified'])
        self.assertEqual(stats['pair_samples'],2+2*3*3)
        self.assertEqual((seen[1]['robot_a'],seen[1]['robot_b']),(seen[2]['robot_a'],seen[2]['robot_b']))
        for sample in seen:
            for side in ('a','b'):
                expected=_state(self.clock['command_chains'][sample['robot_'+side]]['original_clock_nodes'],sample['time_s'])
                for x,y in zip(expected['q7'],sample['state_'+side]['q7']):
                    self.assertAlmostEqual(x,y)
        self.assertEqual({s['group'] for s in seen},{'selected_tasks','protected_tasks'})

    def test_no_decision_on_timeout_or_unresolved_query(self):
        calls=[]
        def unresolved(*args):
            calls.append(args)
            return dict(status='distance_unresolved',lower_bound_m=0.)
        selected,stats=screen_paired_windows(self.components,[self.p],unresolved,deadline_s=0.)
        self.assertEqual((selected,calls),([],[]))
        self.assertTrue(stats['stopped_by_deadline'])
        selected,stats=screen_paired_windows(self.components,[self.p],unresolved)
        self.assertEqual(selected,[self.p])
        self.assertFalse(selected[0]['accepted'])
        self.assertEqual(stats['conflicts'],0)

    def test_risk_alone_neither_accepts_nor_rejects(self):
        scores=[dict(robot_a='A',robot_b='peer_1',time_s=t,collision_risk_score=score)
                for t,score in ((5.2,1.),(2.5,0.))]
        rows=[]
        answer=ranked_conflict(self.clock,scores,lambda *a:dict(status='clear',lower_bound_m=.1),rows.append)
        self.assertIsNone(answer)
        self.assertEqual(len(rows),2)
        rows.clear()
        answer=ranked_conflict(self.clock,scores,lambda *a:dict(status='conflict' if rows else 'clear',
            lower_bound_m=0. if rows else .1),rows.append)
        self.assertEqual(answer['status'],'conflict')
        self.assertEqual(answer['witness']['time_s'],2.5)
        self.assertFalse(answer['witness']['state_a']['glue_on'])
        self.assertFalse(answer['all_pairs_checked'])

