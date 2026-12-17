"""Regression checks for whole-group pose evaluation."""
from unittest import TestCase
from unittest.mock import patch
from copy import deepcopy
import numpy as np

from study_blocked_pose import compare, evaluate, retry_pair


def fixture():
    rows = []
    outcomes = []
    for i,group in enumerate(('a','a','b','c')):
        pool = [dict(i=n,q=[0.]*6+[float(i)+n*.001],wrist=n/30.) for n in [-1,0,24,25,26]]
        rows.append(dict(task=str(i),rank=0,group=group,robot='arm',tool='tip',
                         turn=dict(turn_score=.7,adjust_wrist=True),candidates=pool))
        outcomes.append(dict(task=str(i),rank=0,hits=[25] if i<3 else []))
    return rows,outcomes


class PoseStudy(TestCase):
    def test_failed_anchor_retries_share_queries_and_ignore_rail(self):
        q = {i:[0.]*7 for i in range(7)}
        q[2][0],q[3][6],q[4][1],q[5][1] = 3.,.2,.2,1.
        inspected = []
        result = retry_pair(list(q),q,0,lambda i: inspected.append(i) or i>=2)
        self.assertEqual(inspected,[1,2,3,4])
        self.assertEqual(result,dict(queries=4,next=2,diverse=3))

    def test_exhausted_tail_counts_misses(self):
        q = {i:[0.]*7 for i in range(6)}
        self.assertEqual(retry_pair(list(q),q,1,lambda i:i==2),
                         dict(queries=4,next=2,diverse=2))
        self.assertEqual(retry_pair(list(q),q,2,lambda i:False),
                         dict(queries=3,next=None,diverse=None))
        self.assertEqual(retry_pair(list(q),q,5,lambda i:True)['queries'],0)

    def test_neighbor_exclusion_and_cost(self):
        data,observed=fixture()
        sizes=[]
        def score(x,y,z,*,seed):
            sizes.append(len(y))
            return np.tile([1.,1.,.1,.9,.2],len(z)//5)
        with patch('study_blocked_pose.probabilities',score):
            records=compare(data,observed)
        self.assertEqual(sizes,[6,6,9,9]*2)
        self.assertEqual(records[0]['original'],4)
        self.assertEqual(records[0]['local'],3)
        self.assertEqual(records[3]['local'],5)
        self.assertEqual(records[3]['valid'],0)

    def test_response_of_held_task_never_used_for_fitting_it(self):
        data,observed=fixture()
        alternate=deepcopy(observed)
        alternate[1]['hits']=[24]
        self.assertEqual(list(evaluate(data,observed))[0],list(evaluate(data,alternate))[0])

    def test_reject_misaligned_labels(self):
        data,observed=fixture()
        with self.assertRaises(ValueError):
            compare(data,observed[:-1])
        with self.assertRaises(ValueError):
            compare(data,observed[::-1])
        observed[0]['hits']=[91]
        with self.assertRaises(ValueError):
            compare(data,observed)
