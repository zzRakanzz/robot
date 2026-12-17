import unittest
from unittest.mock import patch
from simultaneous import improve_schedule


def path():
    return dict(q7=[[0],[0],[0]],time_s=[0.,1.,2.],
      events=[dict(phase='glue',start=0.,end=.3),dict(phase='exit',end=1.),dict(phase='air',end=2.)])


class TestImprove(unittest.TestCase):
    @patch('simultaneous.synchronize')
    def test_rejected_trial(self,solve):
        paths={'one':path(),'two':path()}
        prior={'report':{'passed':True,'makespan_s':3.}}
        solve.return_value=None
        self.assertIs(improve_schedule(paths,prior,None,None),prior)
        self.assertEqual(solve.call_args.kwargs['horizon'],3.)
        self.assertEqual(solve.call_args.kwargs['common_s'],.2)
        solve.return_value={'report':{'passed':False}}
        self.assertIs(improve_schedule(paths,prior,None,None),prior)

    @patch('simultaneous.synchronize')
    def test_locked_wait(self,solve):
        paths={'one':path(),'two':path()}
        paths['one']['events'][0]['phase']='wait'
        prior={'report':{'passed':True,'makespan_s':3.}}
        self.assertIs(improve_schedule(paths,prior,None,None),prior)
        solve.assert_not_called()
