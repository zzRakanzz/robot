"""Regression tests for the public completed-export to retiming path."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from glueplan import Planner, InputError
from glueplan.fleet_export import read_reviewed
from glueplan.process import StationBackend


class TestReviewedSource(unittest.TestCase):
    def setUp(self):
        work=tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root=Path(work.name)
        self.case=SimpleNamespace(robots={'x':1,'y':2},seams={'a':0,'b':1},
            scenario=SimpleNamespace(scenario_id='car',profile=SimpleNamespace(profile_id='rail')))
        binding=dict(assignment_id='allocation',scope='receipt',run_id='run')
        checks=[dict(pair=['x','y'],count=4,minimum_m=.009)]
        self.fleet=dict(binding=binding,pending=[],paths={
            r:dict(time_s=[0.,2.],events=[dict(phase='glue',task=t)]) for r,t in zip('xy','ab')},
            report=dict(passed=True,checks=checks,makespan_s=2.))
        self.info=dict(binding,scenario_id='car',planning_profile_id='rail',
            execution_domain='virtual_tcp_route_simulation',pending=[],joint_verified=True,
            verified_count=2,requested_task_ids=['a','b'])

    def publish(self):
        blob=json.dumps(self.fleet).encode()
        (self.root/'fleet.json').write_bytes(blob)
        self.info['fleet_sha256']=hashlib.sha256(blob).hexdigest()
        (self.root/'计算来源.json').write_text(json.dumps(self.info),encoding='utf8')

    def test_native_export(self):
        self.publish()
        self.assertEqual(read_reviewed(self.case,self.root),(self.fleet,self.info))

    def test_changed_profile_or_vehicle(self):
        self.publish()
        self.case.scenario.profile.profile_id='shorter'
        with self.assertRaises(ValueError):read_reviewed(self.case,self.root)
        self.case.scenario.profile.profile_id='rail'
        self.case.scenario.scenario_id='other'
        with self.assertRaises(ValueError):read_reviewed(self.case,self.root)

    def test_missing_identity_and_incomplete_coverage(self):
        for update in (dict(scenario_id=None),dict(assignment_id='other'),dict(pending=['a']),
                       dict(joint_verified=False),dict(verified_count=1),dict(requested_task_ids=['b','c']),
                       dict(execution_domain='formal_process')):
            with self.subTest(change=update),patch.dict(self.info,update):
                self.publish()
                with self.assertRaises(ValueError):read_reviewed(self.case,self.root)

    def test_mutation_after_review(self):
        self.publish()
        with (self.root/'fleet.json').open('ab') as stream:stream.write(b' ')
        with self.assertRaises(ValueError):read_reviewed(self.case,self.root)

    def test_missing_pair_or_failed_clearance(self):
        for checks in ([],[dict(pair=['x','y'],count=1,minimum_m=.006)]):
            self.fleet['report']['checks']=checks
            self.publish()
            with self.assertRaises(ValueError):read_reviewed(self.case,self.root)

    def test_duplicate_task(self):
        self.fleet['paths']['x']['events'][0]['task']='b'
        self.publish()
        with self.assertRaises(ValueError):read_reviewed(self.case,self.root)

    def test_unchanged_source_on_bad_options(self):
        planner=object.__new__(Planner)
        planner.backend=object.__new__(StationBackend)
        self.publish()
        with self.assertRaises(InputError):planner.retime_fleet(self.root,destination=self.root)
        for opts in (dict(max_trials=0),dict(max_trials=True),dict(neural_ranking='false')):
            with self.assertRaises(InputError):
                planner.retime_fleet(self.root,destination=self.root/'new',**opts)
        self.assertEqual(read_reviewed(self.case,self.root),(self.fleet,self.info))
