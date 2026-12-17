"""Air retiming refreshes proposals without reusing stale command timing."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,json,unittest
import glueplan
B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

class ProcessingPairRefreshTests(unittest.TestCase):
    def run_refresh(self,*,saved_sha='before',saved_profile='profile',remaining=60.):
        with patch.object(sys,'path',[str(B),*sys.path]):
            import paper_cooperative_runtime as runtime
            import compose_current_execution as composer
            import process_overlap_seeds as seeds
            with TemporaryDirectory()as tmp:
                folder=Path(tmp);components=dict(run_id='run',profile_id='profile',robot_chains={'left':[{}],'right':[{}]})
                profile=SimpleNamespace(robot_ids=('left','right'));station=SimpleNamespace(scenario=SimpleNamespace(profile=profile))
                old=dict(run_id='run',profile_id=saved_profile,execution_robot_ids=['left','right'],robot_ids=['left','right'],
                    source_command_clock_sha256=saved_sha,start_delay_hints_s=[dict(left=0.,right=99.)])
                current=dict(old,profile_id='profile',source_command_clock_sha256='after',
                    start_delay_hints_s=[dict(left=0.,right=3.)])
                (folder/'processing_overlap.json').write_text(json.dumps(old))
                oracle=object();observed=[]
                with patch.object(composer,'compose_execution',return_value=dict(common_clock=dict(command_clock_sha256='after'))), \
                     patch.object(runtime,'_optimization_remaining',return_value=remaining), \
                     patch.object(seeds,'find_process_overlap_seeds',return_value=current)as search:
                    try:answer=runtime._current_processing_overlap(station,components,folder,oracle,observed.append,{},lambda _:None)
                    except Exception:
                        self.assertEqual(search.call_count,0)
                        raise
                    histories=[json.loads(p.read_text())for p in(folder/'processing_overlap_history').glob('*.json')]
                    if search.called:
                        self.assertIs(search.call_args.args[0],components)
                        self.assertIs(search.call_args.args[2],profile)
                        self.assertIs(search.call_args.args[3],oracle)
                        self.assertEqual(search.call_args.kwargs['wall_seconds'],60.)
                    return answer,search.call_count,histories,json.loads((folder/'processing_overlap.json').read_text()),old

    def test_changed_air_clock_recomputes_actual_pairing_and_preserves_old_record(self):
        answer,calls,history,saved,old=self.run_refresh()
        self.assertEqual(calls,1);self.assertEqual(history,[old]);self.assertEqual(answer,saved)
        self.assertEqual(answer['source_command_clock_sha256'],'after')
        self.assertEqual(answer['start_delay_hints_s'],[dict(left=0.,right=3.)])

    def test_same_commands_reuse_pairing_without_new_search(self):
        answer,calls,history,saved,_=self.run_refresh(saved_sha='after')
        self.assertEqual(calls,0);self.assertEqual(history,[]);self.assertEqual(answer,saved)

    def test_changed_scene_remains_rejected(self):
        with self.assertRaisesRegex(ValueError,'加工配对反例'):
            self.run_refresh(saved_profile='another_vehicle')

    def test_exhausted_budget_never_imports_stale_hints(self):
        answer,calls,history,saved,old=self.run_refresh(remaining=0.)
        self.assertIsNone(answer);self.assertEqual(calls,0);self.assertEqual(history,[]);self.assertEqual(saved,old)

if __name__=='__main__':unittest.main()
