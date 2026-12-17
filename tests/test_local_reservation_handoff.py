"""Keep local reservation repairs eligible for the next temporal stage."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import sys,unittest
import glueplan
B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

def fixture():
    robots=('left','right');chains={r:[dict(task_id='curve_'+r,mode_id='mode_'+r,
        tool_symbol='port',process=dict(time_s=[0.,3.]))]for r in robots}
    target=dict(tasks={r:'curve_'+r for r in robots},
        starts={r:dict(owner_id='mode_'+r)for r in robots},seed_process_start_s={r:10. for r in robots})
    root=dict(candidate_index=0,Cmax_s=20.,phase='local_processing_alignment',
        start_delays_s={r:0. for r in robots},air_node_waits_s={},
        pair_result=dict(status='conflict',witness=dict(time_s=4.)),
        processing_overlap=dict(all_robots_processing_s=3.),
        target_processing_alignment=dict(relative_start_times_preserved=True),
        repair_source=dict(local_processing_target=target))
    child=deepcopy(root);child.update(candidate_index=1,phase='local_air_node_coordination',
        repair_source=dict(root_candidate_index=0,variant='exchange_future_wait_before_conflict'))
    child['pair_result']['witness']['time_s']=6.
    return dict(run_id='run',profile_id='profile',robot_chains=chains),dict(trials=[root,child])

class LocalReservationHandoffTests(unittest.TestCase):
    def test_local_root_and_improved_descendant_do_not_require_start_delay_hint(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from reservation_progress_feedback import select_processing_feedback_seed
            c,t=fixture();before=deepcopy((c,t))
            seed=select_processing_feedback_seed(c,t,prefer_shorter_cycle=True,incumbent_Cmax_s=25.)
            self.assertIsNotNone(seed)
            self.assertEqual(seed['original_candidate_index'],1)
            self.assertIsNone(seed['start_delay_hint_index'])
            self.assertEqual({v['seed_process_start_s']for v in seed['selected_tasks'].values()},{10.})
            self.assertFalse(seed['acceptance_inherited'])
            self.assertEqual((c,t),before)
            self.assertIsNone(select_processing_feedback_seed(c,t,attempted_choice_ids=[seed['choice_id']]))

    def test_changed_mode_or_lost_processing_alignment_cannot_be_handed_off(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from reservation_progress_feedback import select_processing_feedback_seed
            c,t=fixture();c['robot_chains']['left'][0]['mode_id']='different_mode'
            self.assertIsNone(select_processing_feedback_seed(c,t))
            c,t=fixture()
            for trial in t['trials']:trial['target_processing_alignment']['relative_start_times_preserved']=False
            self.assertIsNone(select_processing_feedback_seed(c,t))

if __name__=='__main__':unittest.main()
