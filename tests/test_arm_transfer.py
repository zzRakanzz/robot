import unittest
from pathlib import Path
from unittest.mock import patch
import sys
import glueplan
B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from sdk_arm_transfer import insertions,probe
    from sdk_paired_releases import advance_prefixes
    from sdk_slack_overlap import _intersect

def path(*indices):
    return dict(q7=[[i]*7 for i in indices],time_s=list(range(len(indices))),tool_symbol='straight',
                robot_id='right',body_self_verified=True,static_component=dict(current_required_sampling_complete=True),
                glue_on=[False]*len(indices))

def op(task,first,last):
    return dict(task_id=task,process=path(first,last),incoming_air_path=path(0,first))

class TransferTest(unittest.TestCase):
    def test_prefix_shift_replaces_old_overlap_and_preserves_tail(self):
        spans={'donor':[(0.,2.),(5.,7.),(10.,11.)],'peer':[(0.,2.5),(6.,9.),(12.,13.)]}
        starts={'donor':2.,'peer':0.}
        rows=advance_prefixes(spans,starts,step_s=.125,minimum_s=3.6)
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row['robot'],'donor')
            shifted=[]
            for i,(l,h) in enumerate(spans['donor']):
                move=2.-row['advance'] if i<=row['cut'] else 2.
                shifted.append((l+move,h+move))
            exact=sum(h-l for l,h in _intersect(shifted,spans['peer']))
            self.assertAlmostEqual(row['all_processing_s'],exact)
            self.assertGreater(exact,3.5)
            self.assertEqual(shifted[-1],(12.,13.))

    def setUp(self):
        self.parent=dict(robot_chains=dict(left=[op('long',1,2),op('short',3,4)],right=[op('other',5,6)]),
            final_exits=[dict(robot_id='left',path=path(4,0)),dict(robot_id='right',path=path(6,0))],run_id='parent')
        self.parent['robot_chains']['left'][1]['incoming_air_path']=path(2,0,3)
        self.mode=dict(task_id='long',mode_id='new',robot_id='right',process=path(7,8),tool_symbol='straight',
            body_self_verified=True,whole_process_reachable=True,static_component=dict(current_required_sampling_complete=True))
        self.edges=[path(0,7),path(8,5)]
        self.groups={'straight':'A','inclined':'B'}
    def choices(self):
        return insertions(self.parent,{},self.mode,self.edges,physical_groups=self.groups)
    def test_whole_curve_changes_owner_once(self):
        choice,=self.choices()
        self.assertEqual(choice['receiver_added_s'],2)
        alt=probe(self.parent,self.mode,self.edges,self.groups,choice)
        self.assertFalse(alt['joint_verified'] or alt['accepted'])
        self.assertEqual([[o['task_id'] for o in ops]for ops in alt['robot_chains'].values()],
                         [['short'],['long','other']])
        self.assertEqual(alt['robot_chains']['left'][0]['incoming_air_path']['q7'],path(0,3)['q7'])
        self.assertEqual(alt['robot_chains']['right'][1]['incoming_air_path']['q7'],path(8,5)['q7'])
        self.assertEqual(len(self.parent['robot_chains']['left']),2)
    def test_no_reverse_or_wrong_tool(self):
        self.edges[1]=path(5,8)
        self.assertFalse(self.choices())
        self.edges[1]=dict(path(8,5),tool_symbol='inclined')
        self.assertFalse(self.choices())
    def test_no_unqualified_transfer(self):
        self.edges[0]['body_self_verified']=False
        self.assertFalse(self.choices())
        self.edges[0]=dict(path(0,7),glue_on=[True,False])
        with self.assertRaises(ValueError):self.choices()

