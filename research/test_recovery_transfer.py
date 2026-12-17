from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch, Mock
import numpy as np
from recovery_transfer import growth
from recovery_transfer import extend_pending


class TestExtension(TestCase):
    def test_late_arm_and_original_task_once(self):
        a=SimpleNamespace(curves={'existing':[], 'blocked':[], 'excluded':[]},learning=Mock())
        ranks={'blocked':[(r,0)for r in ('a','b','c')],'excluded':[]}
        found={'a':{'existing':True},'b':{},'c':{}}
        proposals={'a':{'existing':True},'b':{},'c':{'other':True}}
        calls=[]
        def solve(scene,r,k,modes,layers,counts):
            if r=='c':return dict(trip='ok',proposal='accepted')
        with patch('recovery_transfer.growth',solve):
            extend_pending(a,ranks,proposals,found,lambda k,r,c:calls.append((k,r)))
        self.assertEqual(calls,[('blocked','a'),('blocked','c')])
        self.assertEqual(found,{'a':{'existing':True},'b':{},'c':{'blocked':'ok'}})
        self.assertEqual(proposals['c']['blocked'],'accepted')

        a.learning.fit.assert_called_once_with('recovery')

    def test_feedback_uses_only_attempted_joins(self):
        q=np.zeros(7)
        layers=Mock()
        prop={'bridge':{},'process':{}}
        layers.joins.return_value=[((q,q+i,prop),i) for i in range(4)]
        a=SimpleNamespace(arms={('arm','tool'):object()},regs={'arm':{}},
                          curves={'target':[q]},speeds=np.ones(7),
                          clear=lambda r,t,y: -.1 if 0<y[0]<.04 else .002)
        from collections import Counter
        with patch('cold_station.hold'), patch('recovery_transfer.nearby_seeds',return_value=[(0,0,'tool',q)]), \
             patch('recovery_transfer.follow_target',return_value=q), \
             patch('recovery_transfer.follow_seed',return_value=dict(failed=None,u=[0],q7=[q])), \
             patch('recovery_transfer.branch_options',return_value=[]), \
             patch('recovery_transfer.recover_trip',side_effect=[dict(stage='connection'),dict(stage='static_pass',trip='ok')]):
            result=growth(a,'arm','target',{},layers,Counter())
        self.assertEqual(result['trip'],'ok')
        self.assertEqual([v.args for v in layers.observe.call_args_list],
                         [('recovery',0,False),('recovery',1,False),('recovery',2,True)])
