"""Terminal compaction keeps every process, nozzle selection and reservation."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B), *sys.path]):
    import sdk_tail_shortcuts as shortcut


def air(*x):
    return dict(q7=[[i*.1]+[0.]*6 for i in x],time_s=list(range(len(x))),
                glue_on=[False]*len(x),tool_symbols=['side']*len(x))


class TerminalTest(unittest.TestCase):
    def setUp(self):
        self.incoming=air(0,3,1,2)
        self.exit_path=air(2,4,3,0)
        self.op=dict(task_id='Z',process={'time_s':[0.,2.]},incoming_air_path=self.incoming)
        self.components=dict(robot_chains={'last':[self.op]},assignment_id='A',run_id='seed',
                             final_exits=[dict(robot_id='last',path=self.exit_path)])
        self.waits={'last':{'air:last:Z':{'3':1.}}}
        self.execution=dict(start_delays_s={'last':5.},air_node_waits_s=self.waits)
        self.spans={'last':[(9.,11.)],'peer':[(1.,4.)]}
        self.checked=[]
        self.rejected=set()

    def candidates(self):
        def propose(arm_for,robot,path,limits,air_speed,deadline,protected,keep):
            self.assertEqual(protected,(3,) if path is self.incoming else ())
            return [dict(first=0,last=2,duration_s=1.,intervals=40,tool='side',certificate={'certified':True})]
        def check(edge,label,deadline):
            self.checked.append(edge)
            return {'status':'rejected' if edge[1][0] in self.rejected else 'passed'}
        review=SimpleNamespace(check=check,groups={'side':'mounted'})
        with patch.object(sys,'path',[str(B), *sys.path]), \
             patch('sdk_slack_overlap._intervals',return_value=(list(self.spans),self.spans,
                                                               {'last':14.,'peer':10.})), \
             patch.object(shortcut,'propose_shortcuts',side_effect=propose):
            return shortcut.terminal_candidates(self.components,self.execution,'last',review,
                arm_for=None,limits=[1.]*7,air_speed=1.,deadline_s=float('inf'),progress=lambda _:None)

    def test_chain_exit_and_independent_alternatives(self):
        proposals=self.candidates()
        self.assertEqual(len(proposals),3)
        trial,choice,controls=proposals[0]
        self.assertEqual(len(self.checked),2)
        self.assertEqual(choice['saved_s'],2.)
        self.assertAlmostEqual(choice['rail_saved_m'],.6)
        self.assertEqual(controls['air_node_waits_s']['last']['air:last:Z'],{'2':1.})
        self.assertEqual(self.waits['last']['air:last:Z'],{'3':1.})
        self.assertIs(trial['robot_chains']['last'][0]['process'],self.op['process'])
        self.assertEqual(trial['final_exits'][0]['path']['q7'][-1],self.exit_path['q7'][-1])
        self.assertEqual([p[1]['saved_s'] for p in proposals[1:]],[1.,1.])
        self.assertEqual(len({trial['run_id'] for trial,_,_ in proposals}),3)
        self.assertTrue(all(t['run_id']!=self.components['run_id'] and t['requires_new_assignment']
                            for t,_,_ in proposals))
        self.assertTrue(all(not p[0]['accepted'] and not p[0]['joint_verified'] for p in proposals))

    def test_later_peer_processing_protects_incoming(self):
        self.spans['peer']=[(1.,6.)]
        proposals=self.candidates()
        self.assertEqual(len(proposals),1)
        trial,choice,controls=proposals[0]
        self.assertEqual(choice['prefix_end_s'],11.)
        self.assertIs(trial['robot_chains']['last'][0],self.op)
        self.assertEqual(controls['air_node_waits_s'],self.waits)

    def test_static_failure_cannot_pass(self):
        self.rejected={.2}
        self.assertEqual(len(self.candidates()),1)
        self.rejected.add(0.)
        self.assertFalse(self.candidates())

