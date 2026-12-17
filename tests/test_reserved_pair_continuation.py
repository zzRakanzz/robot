"""Interrupted whole-clock checks resume the exact candidate, not a new search."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import json, tempfile, unittest
from test_cold_processing_feedback import fixture, m, sdk_arrival_feedback, schedule_current_execution, runtime


class Oracle:
    def __init__(self):self.queries=0;self.reused=0;self.results={}
    def __call__(self,ra,sa,rb,sb):
        key=(ra,sa['tool_symbol'],tuple(sa['q7']),rb,sb['tool_symbol'],tuple(sb['q7']))
        self.results[key]=dict(status='clear');self.queries+=1
        return self.results[key]


def interrupted(scope):
    components,profile,_,trial,targets,execution=fixture();oracle=Oracle()
    proposal=dict(start_delays_s=trial['start_delays_s'],air_node_waits_s={},
        repair_source=dict(yielding_robot='a',actual_parent_clock_sha256=trial['clock_sha256']))
    def check(clock,query,**kwargs):
        coarse='screen_period_s'in kwargs
        if coarse!=(scope=='coarse_rejection_only'):return dict(status='screen_clear',all_pairs_checked=False,checked_pairs=1)
        for value in(0.,1.):
            state=dict(tool_symbol='tool',q7=[value]*7)
            query('a',state,'b',state)
            kwargs['on_record'](dict(time_s=value,answer=dict(status='clear')))
        raise AssertionError('Budget should stop the second new query')
    with patch.object(m,'compose_execution',return_value=execution), \
            patch.object(sdk_arrival_feedback,'arrival_feedback_proposals',return_value=[]), \
            patch.object(m,'balanced_proposed_repairs',return_value=[proposal]), \
            patch.object(m,'reject_hold_conflicts',return_value=dict(status='hold_screen_clear')), \
            patch.object(schedule_current_execution,'check_pairs',side_effect=check):
        result=m.schedule_reserved_processing_feedback(components,profile,oracle,seed_trial=trial,
            selected_tasks=targets,makespan_bound_s=12.,max_candidates=1,max_new_queries=1)
    return components,profile,oracle,trial,targets,execution,result


class ReservedPairContinuationTests(unittest.TestCase):
    def test_resume_coarse_and_complete_phases_without_recounting_a_branch(self):
        for scope in('coarse_rejection_only','complete_six_pair_check'):
            with self.subTest(scope=scope):
                components,profile,oracle,trial,targets,execution,result=interrupted(scope)
                saved=result['reservation_progress_feedback'];pending=saved['pending_pair_checkpoint']
                self.assertIsNone(result['selected_execution']);self.assertFalse(result['pair_schedule_verified'])
                self.assertIsNone(saved['pending_hold_checkpoint']);self.assertEqual(pending['phase'],scope)
                answers=[dict(status='screen_clear',all_pairs_checked=False,checked_pairs=1),
                    dict(status='sampled_pair_clear',all_pairs_checked=True,checked_pairs=4)]
                with patch.object(m,'compose_execution',return_value=execution), \
                        patch.object(m,'reject_hold_conflicts')as hold, \
                        patch.object(m,'balanced_proposed_repairs')as propose, \
                        patch.object(schedule_current_execution,'check_pairs',side_effect=answers)as check:
                    done=m.schedule_reserved_processing_feedback(components,profile,oracle,seed_trial=trial,
                        selected_tasks=targets,makespan_bound_s=12.,max_candidates=1,
                        initial_branch_attempts=saved['actual_parent_side_attempts'],pending_pair_checkpoint=pending)
                hold.assert_not_called();propose.assert_not_called();self.assertEqual(check.call_count,2)
                self.assertTrue(done['pair_schedule_verified']);self.assertIs(done['selected_execution'],execution)
                self.assertFalse(done['accepted']);self.assertTrue(done['static_sampling_completion_required'])
                final=done['reservation_progress_feedback']
                self.assertEqual(final['actual_parent_side_attempts'],saved['actual_parent_side_attempts'])
                self.assertEqual(final['resumed_pair_count'],1);self.assertIsNone(final['pending_pair_checkpoint'])

    def test_changed_pending_candidate_clock_is_rejected(self):
        components,profile,oracle,trial,targets,execution,result=interrupted('complete_six_pair_check')
        pending=result['reservation_progress_feedback']['pending_pair_checkpoint']
        changed=deepcopy(execution);changed['common_clock']['clock_sha256']='different'
        with patch.object(m,'compose_execution',return_value=changed),self.assertRaisesRegex(ValueError,'clock changed'):
            m.schedule_reserved_processing_feedback(components,profile,oracle,seed_trial=trial,
                selected_tasks=targets,makespan_bound_s=12.,pending_pair_checkpoint=pending)

    def test_ordinary_history_returns_the_complete_pair_checkpoint(self):
        components,profile,oracle,trial,targets,execution,answer=interrupted('complete_six_pair_check')
        physical=dict(body='actual');context=dict(execution_component_run_id='run',assignment_id='assignment',
            profile_id='profile',scenario_id='car',physical_components_sha256=runtime.fingerprint(physical))
        result=dict(run_id='run',assignment_id='assignment',planning_profile_id='profile',scenario_id='car',physical_components=physical)
        with tempfile.TemporaryDirectory()as td:
            folder=Path(td);attempt=folder/'reservation_progress_feedback/attempt_000';attempt.mkdir(parents=True)
            for name,data in [('input_context',dict(binding=context,method_revision='revision')),
                    ('feedback_result',answer['reservation_progress_feedback']),('seed_source',dict(trial=trial,selected_tasks=targets))]:
                (attempt/(name+'.json')).write_text(json.dumps(data),encoding='utf-8')
            restored=runtime._processing_feedback_history(folder,result,context,'revision')
        self.assertIsNone(restored['pending_hold_checkpoint'])
        self.assertEqual(restored['pending_pair_checkpoint'],answer['reservation_progress_feedback']['pending_pair_checkpoint'])
        self.assertEqual(restored['pending_seed_source']['trial'],trial)


if __name__=='__main__':unittest.main()
