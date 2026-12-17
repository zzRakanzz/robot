"""Current allocation proof must expose the actual shared processing windows."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys,unittest
import glueplan
sys.path.insert(0,str(Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'))
import paper_cooperative_runtime as runtime
import current_verified_playback as playback
sys.path.pop(0)


class AssignmentPlaybackWindowTests(unittest.TestCase):
    def test_assignment_keeps_catalogue_windows_and_its_own_allocation_binding(self):
        for count in(2,3,5):
            robots=['arm'+str(i)for i in range(count)]
            station=SimpleNamespace(scenario=SimpleNamespace(scenario_id='scene',
                profile=SimpleNamespace(robot_ids=robots)),
                original_source=dict(segments=[dict(segment_id='task'+r)for r in robots]))
            rows=[dict(time_s=t,robots={r:dict(glue_on=1.<=t<1.5,
                phase='process'if 1.<=t<1.5 else'hold',seam_id='task'+r)for r in robots})for t in(0.,1.,1.5,2.)]
            publication=dict(batch_id='actual_batch',summary=dict(covered_count=count,makespan_s=2.),clock=dict(rows=rows))
            with patch.object(playback,'deferred_tasks',return_value=set()),patch.object(playback,'input_backend',return_value=Path('unused_input')):
                catalog=playback.CurrentVerifiedPlayback(station).summary(data=publication)
                proof=runtime.assignment_playback_proof(station,publication,dict(run_id='new_allocation',assignment_id='new_assignment'))
            self.assertEqual(proof['synchronous_dispensing_windows'],catalog['synchronous_dispensing_windows'])
            self.assertEqual(len(proof['synchronous_dispensing_windows']),1)
            self.assertEqual(proof['synchronous_dispensing_windows'][0]['duration_s'],.5)
            self.assertEqual(proof['simultaneous_dispensing_count_durations_s'][str(count)],.5)
            self.assertEqual(proof['paper_assignment_link'],dict(run_id='new_allocation',assignment_id='new_assignment'))
            self.assertEqual(proof['execution_robot_ids'],robots)


if __name__=='__main__':unittest.main()
