"""Forecasts prioritize actual checks; they never remove ordinary samples."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import sys,unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

def fixture():
    nodes={r:[dict(time_s=t,q7=[t if r=='b'else 0.]*7,tool_symbol='port',
        glue_on=False,phase='hold'if r=='a'else'approach',owner_id='air_wait:entry:0'if r=='a'else'entry')
        for t in(0.,10.)]for r in('a','b')}
    events=[dict(robot_id='a',owner_id='air_wait:entry:0',event_code=code,time_s=t,sequence=i)
        for i,(code,t)in enumerate((('WAIT_START',0.),('WAIT_END',10.)))]
    return dict(command_chains={r:dict(original_clock_nodes=n)for r,n in nodes.items()},original_events=events)

class NeuralHoldInspectionTests(unittest.TestCase):
    def run_screen(self,forecasts,conflict_at=None):
        with patch.object(sys,'path',[str(B),*sys.path]):
            import reservation_progress_feedback as core
            raw=fixture();calls=[];records=[]
            proposal=dict(start_delays_s={},air_node_waits_s={},repair_source=dict(
                temporal_neural_ranking=dict(forecast_pair_checks=forecasts)))
            before=deepcopy(proposal)
            def oracle(a,sa,b,sb):
                at=sb['q7'][0];calls.append(at)
                return dict(status='conflict'if conflict_at is not None and abs(at-conflict_at)<1e-8 else'clear')
            with patch.object(core,'compose_execution',return_value=raw):
                result=core.reject_hold_conflicts({},None,proposal,oracle,records.append)
            self.assertEqual(before,proposal)
            return result,calls,records

    def test_high_risk_instant_rejected_by_actual_geometry_first(self):
        forecast=[dict(robot_a='a',robot_b='b',time_s=9.,collision_risk_score=.99)]
        result,calls,records=self.run_screen(forecast,9.)
        self.assertEqual(calls,[9.])
        self.assertEqual(result['status'],'hold_screen_conflict')
        self.assertEqual(records[0]['inspection_order'],'neural_forecast_first')
        self.assertFalse(result['all_pairs_checked'])

    def test_clear_forecast_keeps_all_ordinary_samples_and_original_peer_nodes(self):
        baseline,ordinary,_=self.run_screen([])
        result,calls,_=self.run_screen([dict(robot_a='a',robot_b='b',time_s=9.123,collision_risk_score=.99)])
        self.assertEqual(result['status'],baseline['status'])
        self.assertEqual(calls[0],9.123)
        self.assertEqual(calls[1:],ordinary)
        self.assertFalse(result['all_pairs_checked'])

    def test_low_forecast_does_not_hide_unpredicted_collision(self):
        forecast=[dict(robot_a='a',robot_b='b',time_s=9.,collision_risk_score=.01),
            dict(robot_a='a',robot_b='b',time_s=11.,collision_risk_score=1.)]
        result,calls,_=self.run_screen(forecast,.2)
        self.assertEqual(result['status'],'hold_screen_conflict')
        self.assertEqual(calls[0],9.)
        self.assertAlmostEqual(result['witness']['time_s'],.2)
        self.assertNotIn(11.,calls)

if __name__=='__main__':unittest.main()
