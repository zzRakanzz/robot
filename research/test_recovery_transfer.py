from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from recovery_transfer import extend_pending


class TestExtension(TestCase):
    def test_late_arm_and_original_task_once(self):
        a=SimpleNamespace(curves={'existing':[], 'blocked':[], 'excluded':[]},learning=None)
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
