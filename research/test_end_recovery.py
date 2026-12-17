import unittest
from types import SimpleNamespace
from unittest.mock import patch,Mock
from end_recovery import recover_ends,end_direction

class TestEndRecovery(unittest.TestCase):
    def test_relative_coordinates(self):
        for dx in (-4,0,9):
            for x,want in ((-1,-1),(0,0),(1,0),(3,1)):
                self.assertEqual(end_direction([[dx+x,1,3]],[(dx,0,1),(dx+2,1,1)]),want)

    def example(self):
        found={k:{'old'+k:dict(q7=[[0],[1]])}for k in ('near','far','excluded')}
        windows=[(0,0,1),(2,0,1)]
        openings={k:(windows,1,0,3 if k=='near' else 1)for k in found}
        a=SimpleNamespace(curves={'test':[[3,0,0]]},learning=Mock(),
                          allowed={'test':{'near','far'}})
        return a,openings,{'test':[(k,0)for k in ('excluded','far','near')]},found

    @patch('end_recovery.candidates',return_value=[{}])
    @patch('end_recovery.attempt')
    def test_unavailable_near_arm_does_not_block_distant_arm(self,attempt,candidates):
        args=self.example()
        attempt.side_effect=[(None,{}),(dict(trip='ok'),{})]
        recover_ends(*args,Mock())
        self.assertEqual([c.args[2]for c in candidates.call_args_list],['near','far'])
        self.assertEqual(args[3]['far']['test'],'ok')
        self.assertNotIn('test',args[3]['near'])

    @patch('end_recovery.candidates',return_value=[{}])
    @patch('end_recovery.attempt',return_value=(dict(trip='pass'),{}))
    def test_single_owner(self,attempt,candidates):
        args=self.example()
        recover_ends(*args,Mock())
        self.assertEqual(attempt.call_count,1)
        self.assertEqual(args[3]['near']['test'],'pass')

    @patch('end_recovery.candidates',return_value=[{}])
    @patch('end_recovery.attempt')
    def test_indirect_only_after_both_direct_attempts(self,attempt,candidates):
        args=self.example()
        attempt.side_effect=[(None,{}),(None,{}),(dict(trip='bridge'),{})]
        recover_ends(*args,Mock())
        self.assertEqual([c.args[4]for c in attempt.call_args_list],[False,False,True])
        self.assertEqual(args[3]['far']['test'],'bridge')

    @patch('end_recovery.lift_connection',return_value=(None,{}))
    @patch('end_recovery.candidates',return_value=[])
    @patch('end_recovery.tool_candidates',return_value=[{'tool':'t'}])
    @patch('end_recovery.attempt')
    def test_interior_access_recovers_after_direct_rejection(self,attempt,tool,outer,lift):
        a,windows,choices,found=self.example()
        a.curves['test']=[[1,0,0]]
        choices['test']=[('near',0,-1,0),('far',0,1,0)]
        attempt.side_effect=[(None,{}),(None,{}),(dict(trip='ok'),{})]
        recover_ends(a,windows,choices,found,Mock())
        outer.assert_not_called()
        self.assertEqual([c.args[3] for c in tool.call_args_list],[-1,1])
        self.assertEqual([c.args[4] for c in attempt.call_args_list],[False,False,True])
        self.assertEqual(found['near']['test'],'ok')
        self.assertNotIn('test',found['far'])

    @patch('end_recovery.lift_connection',return_value=(dict(trip='recovered'),{}))
    @patch('end_recovery.tool_candidates',return_value=[{'tool':'t'}])
    @patch('end_recovery.attempt',return_value=(None,{}))
    def test_lift_preempts_indirect_search(self,attempt,tool,lift):
        a,windows,choices,found=self.example()
        a.curves['test']=[[1,0,0]]
        choices['test']=[('near',0,-1,0),('far',0,1,0)]
        recover_ends(a,windows,choices,found,Mock())
        self.assertEqual([c.args[4] for c in attempt.call_args_list],[False,False])
        lift.assert_called_once()
        self.assertEqual(found['near']['test'],'recovered')
        self.assertNotIn('test',found['far'])
