"""Opening delays and in-flight transfers share one continuous time change."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    from sdk_joint_intervals import shared_gaps
    from sdk_tail_order import _check_interval_binding
    from sdk_exchange_search import _concurrency


class MixedGapTest(unittest.TestCase):
    def setUp(self):
        self.spans = {'later': [(9.,12.)], 'first': [(1.,2.),(8.,10.)],
                      'peer': [(2.,3.),(10.,11.)], 'park': []}
        self.ends = dict(later=15., first=12., peer=14., park=9.)
    def test_pending_first_move_limits_common_shift(self):
        gaps=shared_gaps(self.spans,self.ends,'later',initial_delays={'later':2.25})
        self.assertEqual(gaps, [(2.25,3.,8.,{'later':0,'first':1,'peer':1})])
        gain,_,_,ids=gaps[0]
        revised={r:[(a-g,b-g)for i,(a,b)in enumerate(seq)
                 for g in (gain if i>=ids[r] else 0.,)]for r,seq in self.spans.items()}
        self.assertEqual(_concurrency(revised,{}),_concurrency(self.spans,{}))
    def test_other_robot_return_and_insufficient_start_delay(self):
        self.assertFalse(shared_gaps(self.spans,self.ends,'later',initial_delays={}))
        self.ends['park']=14.75
        self.assertEqual(shared_gaps(self.spans,self.ends,'later',initial_delays={'later':2.})[0][0],.25)
        self.ends['park']=15.
        self.assertFalse(shared_gaps(self.spans,self.ends,'later',initial_delays={'later':2.}))
    def test_active_lead_two_pending_peers(self):
        spans={'a':[(0.,1.),(9.,12.)], 'b':[(8.,10.)], 'c':[(10.,12.)]}
        ends=dict(a=17.,b=13.,c=15.)
        self.assertEqual(shared_gaps(spans,ends,'a',initial_delays={'b':6.,'c':1.5}),
                         [(1.5,1.,8.,{'a':1,'b':0,'c':0})])
    def test_move_to_earlier_start_cannot_hide_a_modified_path(self):
        air=dict(q7=[[0.]*7,[.02]*7],time_s=[0.,1.],tool_symbol='x',glue_on=[False,False])
        source=dict(robot_chains={'peer':[dict(task_id='x',incoming_air_path=air)]},
                    final_exits=[dict(robot_id='peer',path=air)])
        trial=deepcopy(source)
        trial.update(changed_robot='peer',interval_selection={'peer':(0,)},air_shortcuts=[],
                     saved_s=.2,released_starts={'peer':dict(before_s=1.,after_s=.8)})
        _check_interval_binding(source,trial)
        for bad in (-.1,.7,1.1):
            trial['released_starts']['peer']['after_s']=bad
            with self.assertRaisesRegex(ValueError,'Inconsistent start'):
                _check_interval_binding(source,trial)
        trial['released_starts']['peer']['after_s']=.8
        trial['robot_chains']['peer'][0]['incoming_air_path']['q7'][0][0]=.7
        with self.assertRaisesRegex(ValueError,'Unbound paired motion'):
            _check_interval_binding(source,trial)

