"""Rail turns are proposals requiring static and common-time review."""
from pathlib import Path
from unittest.mock import patch
import sys
import unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from sdk_air_shortcut import contract_rail_turn,propose_air_refinement
    from sdk_rail_turns import turn_candidates,apply_chord,propose_exit_turns

def path(values):
    n=len(values)
    return dict(q7=[[x]+[0.]*6 for x in values],time_s=list(range(n)),
                tool_symbols=['x']*n,glue_on=[False]*n)

class RailTurns(unittest.TestCase):
    def test_blocked_direct_connection_keeps_joint_sequence_in_assignment(self):
        p=path([0,1,0]);p.update(proposal_id='parent');p['q7'][1][1]=.5
        components=dict(robot_chains={'a':[dict(task_id='s',incoming_air_path=p)]},final_exits=[])
        run=dict(common_clock=dict(original_events=[dict(event_code='EXECUTION_END',time_s=3,robot_id='a')]),
                 start_delays_s={'a':0})
        def solve(count):
            return propose_air_refinement(components,run,duration_for=lambda *args:.5,
                verify_edge=lambda r,x,y,dt,t:dict(valid=x[1]!=y[1],status='passed'),
                edge_budget_for=lambda path:count)
        self.assertFalse(solve(0)['changed'])
        res=solve(12)
        q=res['components']['robot_chains']['a'][0]['incoming_air_path']
        self.assertEqual(q['candidate_kind'],'rail_peak_contraction')
        self.assertNotEqual(q['proposal_id'],p['proposal_id'])
        self.assertFalse(res['accepted'])
        self.assertEqual(q['q7'][1][1],.5)

    def test_contract_both_rail_directions_with_obstruction(self):
        for sign in (-1,1):
            p=path([0,sign,sign,0])
            for k,q in enumerate(p['q7']):q[1]=k*.2
            def check(a,b,dt,tool):
                return dict(status='passed',valid=max(abs(a[0]),abs(b[0]))>=.5)
            result=contract_rail_turn(p,[],lambda a,b,t:.25,check,steps=4)
            new=result['path']
            self.assertEqual([q[0] for q in new['q7']],[0,sign*.5,sign*.5,0])
            self.assertEqual([q[1:] for q in p['q7']],[q[1:] for q in new['q7']])
            self.assertEqual(len(result['rail_edge_proofs']),3)
            self.assertAlmostEqual(new['time_s'][-1],.75)
            self.assertTrue(all(b-a>=.25 for a,b in zip(new['time_s'],new['time_s'][1:])))
            self.assertTrue(result['peer_reverification_required'])
            self.assertFalse(new['joint_verified'])
            self.assertEqual(p['q7'][1][0],sign)

    def test_no_contraction_at_protected_points(self):
        p=path([0,1,0]);p['q7'][1][1]=.5
        def run(held=()):
            return contract_rail_turn(p,held,lambda *a:.25,lambda *a:dict(valid=True,status='passed'))
        self.assertIsNone(run([1]))
        p['tool_symbols'][1]='other'
        self.assertIsNone(run())
        p['tool_symbols'][1]='x';p['glue_on'][1]=True
        self.assertIsNone(run())
        p['glue_on'][1]=False
        self.assertIsNone(contract_rail_turn(p,[],lambda *a:.2,lambda *a:dict(valid=True,status='budget_pending')))
        self.assertIsNone(contract_rail_turn(p,[],lambda *a:1.,lambda *a:dict(valid=True,status='passed')))

    def test_exit_conflict_removes_only_one_new_exit(self):
        import time
        robots=('p','q')
        exits=[dict(robot_id=r,task_id='end'+r,path=dict(path([0,.4,.2]),
               robot_id=r,proposal_id='src'+r))for r in robots]
        components=dict(final_exits=exits,robot_chains={r:[]for r in robots})
        run=dict(start_delays_s={'p':1.,'q':0.},air_node_waits_s={'p':{'exit:p':{'2':1.}}},
                 common_clock=dict(original_events=[dict(event_code='EXECUTION_END',
                 time_s=i+2.,robot_id=r)for i,r in enumerate(robots)]))
        def candidate(arm,r,p,v,**kw):return dict(v,duration_s=.8)
        def trial(skip):
            return propose_exit_turns(components,run,arm_for=lambda *_:None,limits=[1.]*7,
                air_speed=1.,verify_edge=lambda *args:dict(status='passed',valid=True),
                deadline_s=time.perf_counter()+10,conflicts=skip)
        with patch.object(sys,'path',[str(B),*sys.path]),patch('sdk_rail_turns.qualify_chord',candidate):
            first=trial(set())
            self.assertEqual(first['air_node_waits_s']['p']['exit:p'],{'1':1.})
            self.assertEqual(len(first['changes']),2)
            second=trial({('p',first['components']['final_exits'][0]['path']['proposal_id'])})
            self.assertEqual([x['robot_id']for x in second['changes']],['q'])
            self.assertEqual(second['air_node_waits_s'],run['air_node_waits_s'])
            self.assertEqual(second['components']['final_exits'][0],exits[0])
            self.assertEqual(len(exits[1]['path']['q7']),3)
            self.assertFalse(second['joint_verified'])

    def test_no_turn_and_protected_stop(self):
        self.assertFalse(turn_candidates(path([0,.3,.7])))
        self.assertFalse(turn_candidates(path([0,.4,.2]),protected=[1]))

    def test_cut_matches_distance_and_preserves_next_switch(self):
        p=path([0,.4,.2,.3])
        p['tool_symbols'][-1]='y'
        v=turn_candidates(p)[0]
        self.assertEqual((v['first'],v['last']),(0,2))
        self.assertAlmostEqual(v['rail_saved_m'],.4)
        with patch.object(sys,'path',[str(B),*sys.path]):
            q=apply_chord(p,dict(v,duration_s=.8))
        self.assertEqual(q['source_node_indices'],[0,2,3])
        self.assertEqual(q['time_s'],[0,.8,1.8])
        self.assertEqual(q['nozzle_selection_events'][0]['time_s'],1.8)
        self.assertFalse(q['joint_verified'] or q['accepted'] or q['body_self_verified'])
        self.assertEqual(p['time_s'],[0,1,2,3])

    def test_never_shorten_dispensing_or_change_tool_inside_chord(self):
        p=path([0,.4,.2])
        p['glue_on'][1]=True
        with self.assertRaises(ValueError):turn_candidates(p)
        p['glue_on'][1]=False
        p['tool_symbols'][1]='y'
        self.assertFalse(turn_candidates(p))
        with patch.object(sys,'path',[str(B),*sys.path]):
            with self.assertRaises(ValueError):apply_chord(p,dict(first=0,last=2,duration_s=.5))

