"""Check exact overlap accounting, paired choices and binding of a second altered arm."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    from sdk_joint_intervals import _advance, _labels, _occupied, joint_options
    from sdk_exchange_search import _concurrency
    from sdk_tail_order import _check_interval_binding
    from shared_route_common_time import motion_path_id


class JointWindowTest(unittest.TestCase):
    def test_glue_coincidence_requires_paired_move(self):
        spans={'arm-1':[(3.,5.)], 'arm-2':[(3.,5.)], 'parked':[]}
        ends={'arm-1':7.,'arm-2':6.,'parked':1.}
        gain={'arm-1':{0:.65},'arm-2':{0:.65}}
        options=joint_options(spans,ends,'arm-1','arm-2',gain,float('inf'))
        self.assertEqual(len(options),1)
        key, selected=options[0]
        self.assertEqual(key[:3],(6.35,0.,-2.))
        self.assertEqual(selected,{'arm-1':(0,), 'arm-2':(0,)})
        gain['arm-2']={}
        self.assertEqual(joint_options(spans,ends,'arm-1','arm-2',gain,float('inf')),[])

    def test_exact_overlaps_include_disconnected_windows_and_simultaneous_boundaries(self):
        spans={'p':[(4.,5.),(7.,8.),(11.,11.75)],'q':[(1.,7.),(8.,10.)],
               'r':[(3.,5.),(5.,7.),(10.,11.)],'s':[(2.,4.),(6.,9.)],'idle':[]}
        score=_occupied(spans,'p')
        self.assertEqual(score(3.,7.),[0.,2.,2.,0.])
        gains={0:.31,1:1.07,2:.112,3:.068}
        base=_concurrency(spans,{})
        choices=_labels(spans,'p',gains,100,float('inf'))
        self.assertEqual(len(choices),16)
        for saved,delta,ids in choices:
            self.assertAlmostEqual(saved,sum(gains[i] for i in ids))
            result=_concurrency(dict(spans,p=_advance(spans['p'],gains,ids)),{})
            for k in range(2,len(spans)+1):
                self.assertAlmostEqual(result[k]-base[k],delta[k-2])

    def test_budget_expiry_produces_no_unchecked_choice(self):
        self.assertEqual(joint_options({'a':[(1.,3.)],'b':[(2.,3.)]}, {'a':4.,'b':3.5},
            'a','b',{'a':{0:.25},'b':{0:.25}},-1.),[])

    def test_slow_unchanged_arm_caps_gain(self):
        key,_=joint_options({'a':[(3.,4.)],'b':[(3.,4.)],'c':[(1.,2.)]},
            {'a':7.,'b':6.95,'c':6.9},'a','b',{'a':{1:.4},'b':{1:.25}},float('inf'))[0]
        self.assertEqual(key[0],6.9)

    def test_second_robot_has_no_unbound_joint_change(self):
        arms=['a','b']
        def air(dt):
            return dict(q7=[[0.]*7,[.02]*7],time_s=[0.,dt],tool_symbol='a',glue_on=[False,False])
        source=dict(robot_chains={r:[dict(task_id=r,incoming_air_path=air(1.))] for r in arms},
            final_exits=[dict(robot_id=r,path=air(1.)) for r in arms])
        trial=deepcopy(source)
        trial.update(changed_robot='a', interval_selection={r:(0,) for r in arms}, air_shortcuts=[])
        for r in arms:
            trial['robot_chains'][r][0]['incoming_air_path']=air(.8)
            trial['air_shortcuts'].append(dict(robot_id=r,operation_index=0,
                source_motion_id=motion_path_id(r,air(1.)), revised_motion_id=motion_path_id(r,air(.8)),
                before_edges_sha256='same',after_edges_sha256='same',identical_edge_tuples=True))
        _check_interval_binding(source,trial)
        release=deepcopy(trial)
        release['robot_chains']['b']=deepcopy(source['robot_chains']['b'])
        release['air_shortcuts'].pop()
        release.update(saved_s=.2,released_holds={'b':dict(operation='air:b:b',by_node_s={'0':.2},saved_s=.2)})
        _check_interval_binding(source,release)
        release['released_holds']['b']['by_node_s']['0']=.11
        with self.assertRaisesRegex(ValueError,'Inconsistent wait'):
            _check_interval_binding(source,release)
        release['released_holds']['b']['by_node_s']['0']=.2
        release['robot_chains']['b'][0]['incoming_air_path']=air(.8)
        with self.assertRaisesRegex(ValueError,'Unbound paired motion'):
            _check_interval_binding(source,release)
        trial['robot_chains']['b'][0]['incoming_air_path']['q7'][1][1]=.12
        with self.assertRaises(ValueError):
            _check_interval_binding(source,trial)

