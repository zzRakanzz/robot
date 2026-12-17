from pathlib import Path
import runpy
import unittest

compare = runpy.run_path(str(Path(__file__).resolve().parents[1]/"examples/compare_schedules.py"))["compare"]


def example(n, shift=0.):
    robots = [str(i) for i in range(n)]
    jobs = [dict(seam_id=str(k), robot_id=r, order=1, mode_id=r,
                 process_start_s=1.+shift, process_end_s=2.+shift) for k,r in enumerate(robots)]
    jobs.append(dict(seam_id='next',robot_id='0',order=2,mode_id='0',
                     process_start_s=2.+shift,process_end_s=3.+shift))
    clock = dict(execution_robot_ids=robots, makespan_s=4.+shift, assignments=jobs, covered_count=len(jobs),
                 task_ids=[j['seam_id'] for j in jobs], clock_sha256="test", total_rail_distance_m=2.,
                 motion_overlap=dict(glue_on=dict(all_robot_s=1.)))
    return dict(verified_playback=clock, accepted=True, joint_verified=True, has_complete_schedule=True,
                scenario_id='case', constraint={}, physical_components={}, run_id='trial')


class ComparisonTests(unittest.TestCase):
    def test_touching_intervals_with_variable_roster(self):
        for n in (2,3,4,6):
            report = compare(example(n),example(n,-.25))
            self.assertEqual(report['seconds_saved'],.25)
            self.assertEqual(len(report['changes']),n+1)
            self.assertEqual(report['after']['seconds_by_dispensing_count'],[1.75,1.]+[0.]*(n-2)+[1.])
            self.assertEqual(report['after']['simultaneous_windows'][0]['end_s'],1.75)

    def test_physical_configuration_or_roster_changed(self):
        for other in (example(3),dict(example(4),physical_components={'rails':'different'})):
            with self.assertRaisesRegex(ValueError,'identical stations'):
                compare(example(4),other)

    def test_wrong_overlap_and_invalid_processing_are_rejected(self):
        bad=example(4)
        bad['verified_playback']['assignments'][-1]['process_start_s']=1.99
        with self.assertRaisesRegex(ValueError,'Overlapping'):
            compare(example(4),bad)
        with self.assertRaisesRegex(ValueError,'accepted'):
            compare(example(4),dict(example(4),accepted=False))

