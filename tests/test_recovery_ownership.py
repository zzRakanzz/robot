"""Recovery may borrow a posture but not its source arm's eligibility."""
import unittest

from glueplan.fleet_repair import recover_missing
from glueplan.route_recovery import recovery_seeds
from glueplan.station_fleet import eligible_owners
from glueplan._engine.workspace.abb_planner_release.backend.cross_side_constraint import (
    resolve_policy, validate_assignments,
)
from test_route_recovery import Arm


class RecoveryOwnership(unittest.TestCase):
    def setUp(self):
        self.points={'positive':[[1.,2.1,0.],[2.,2.3,0.]],
                     'spanning':[[1.,2.3,0.],[2.,1.98,0.]],
                     'band':[[1.,2.,0.],[2.,2.0005,0.]]}
        self.bases={'front':[1.,1.,0.],'rear':[-2.,1.,0.],'near':[2.,3.,0.]}
        self.policy=resolve_policy(dict(center_y_m=2.)).to_dict()
        self.allowed=eligible_owners(self.points,self.bases,self.policy)

    def test_shifted_plane_allows_help_across_front_and_rear(self):
        self.assertEqual(self.allowed['positive'],{'front','rear'})
        for k in ['spanning','band']:
            self.assertEqual(self.allowed[k],set(self.bases))
        alternate=eligible_owners(self.points,self.bases,dict(center_y_m=2.,mode='geometry_feasible'))
        self.assertEqual(alternate['positive'],set(self.bases))

    def test_terminal_review_uses_actual_owner(self):
        with self.assertRaisesRegex(ValueError,'SAME_SIDE_FORBIDDEN: positive -> near'):
            validate_assignments([dict(seam_id='positive',robot_id='near')],
                                 self.points,self.bases,self.policy)

    def test_disallowed_resume_is_rejected_before_search(self):
        bad={'near':dict(events=[dict(phase='glue',task='positive')])}
        with self.assertRaisesRegex(ValueError,'SAME_SIDE_FORBIDDEN'):
            recover_missing(bad,self.points,{},None,None,None,None,
                            allowed_waits=None,allowed_owners=self.allowed)

    def test_no_eligible_arm_does_not_become_a_same_side_fallback(self):
        path=dict(q7=[[0.]*7]*2,time_s=[0.,1.],events=[dict(phase='air',start=0.,end=1.)])
        arms={('near','t'):Arm()}
        paths={'near':path}
        curves={'line':[[.02,0.,0.],[.04,0.,0.]]}
        self.assertTrue(recovery_seeds(paths,curves,arms)['line'])
        mode=dict(task_id='line',robot_id='near',tool_symbol='t',mode_id='hint',
                  body_self_verified=True,current_numeric_pass=True,process={})
        def skipped(*args):
            self.fail('An ineligible trial consumed geometry or timing queries')
        def late(*args):
            yield dict(task='line',robot='near',tool='t',method='opening_retry',mode_id='remote')
        result=recover_missing(paths,curves,arms,skipped,skipped,skipped,skipped,
            max_trials=2,allowed_waits=None,process_modes=[mode],opening_search=late,
            allowed_owners={'line':frozenset()})
        self.assertEqual(result['pending'],['line'])
        self.assertEqual(result['attempts'],[])
        self.assertEqual(result['projected_traces'],[])

    def test_recovery_quota_is_spent_on_eligible_arms(self):
        paths={}
        arms={}
        for r in ['near','front','rear']:
            path=dict(q7=[[0.]*7]*2,time_s=[0.,1.],events=[dict(phase='air',start=0.,end=1.)])
            paths[r]=path
            arms[r,'t']=Arm()
        options=recovery_seeds(paths,{'positive':[[.02,0.,0.],[.04,0.,0.]]},arms,
                               allowed_owners=self.allowed)
        self.assertEqual({s['robot'] for s in options['positive']},{'front','rear'})
