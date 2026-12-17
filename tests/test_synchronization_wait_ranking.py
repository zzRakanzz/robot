"""An unchanged conflict pair can induce a new third-arm reservation."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
from unittest.mock import patch
import sys,unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

class SynchronizationWaitRankingTests(unittest.TestCase):
    def rank(self,previous_wait=0.):
        with patch.object(sys,'path',[str(B),*sys.path]):
            import temporal_reservation_policy as policy
            robots=('lead','peer','synchronized')
            ranker=policy.TemporalProposalRanker(B/'neural_temporal/temporal_ranker.npz',
                SimpleNamespace(robot_ids=robots),lambda *args:None)
            ranker._normalizer=lambda a,b:dict(origin_world_m=[0,0,0],length_scale_m=2.)
            nodes={r:dict(original_clock_nodes=[dict(time_s=t,q7=[0.]*7,tool_symbol='port',
                glue_on=False,phase='hold',owner_id='entry')for t in(0.,100.)])for r in robots}
            events=[]
            for owner,begin,end in(('air_wait:sync_entry:2',50.,60.),('air_wait:unchanged:0',80.,90.)):
                for code,t in(('WAIT_START',begin),('WAIT_END',end)):
                    events.append(dict(robot_id='synchronized',owner_id=owner,event_code=code,
                        time_s=t,sequence=len(events)))
            raw=dict(original_events=events,command_chains=nodes,Cmax_s=100.)
            parent=dict(clock_sha256='parent',air_node_waits_s={'synchronized':{
                'sync_entry':{'2':previous_wait},'unchanged':{'0':10.}}})
            proposal=dict(start_delays_s={},air_node_waits_s={'synchronized':{
                'sync_entry':{'2':10.},'unchanged':{'0':10.}}},repair_source=dict(
                yielding_robot='lead',reserved_robot='peer',actual_counterexample=dict(time_s=5.)))
            original=deepcopy((parent,proposal));calls=[]
            def predict(history,*args,**kwargs):
                pair=(history[-1]['robot_a'],history[-1]['robot_b'])
                at=history[-1]['time_s']+.3;calls.append((*pair,at))
                return dict(collision_risk_score=.99 if 'synchronized'in pair and at>50. else .01)
            with patch.object(policy,'compose_execution',return_value=raw),patch.object(ranker.model,'predict',side_effect=predict):
                result=ranker({},parent,proposal)
            self.assertEqual(parent,original[0])
            self.assertEqual(proposal['air_node_waits_s'],original[1]['air_node_waits_s'])
            return result,calls

    def test_new_third_arm_hold_is_scored_against_every_other_arm(self):
        result,calls=self.rank()
        self.assertEqual(result['collision_risk_score'],.99)
        self.assertEqual({(a,b)for a,b,t in calls if t>50.},
            {('lead','synchronized'),('peer','synchronized')})
        self.assertTrue(any(abs(t-55.)<1e-8 for a,b,t in calls if a=='peer'))
        self.assertEqual(len(result['changed_wait_intervals']),1)
        self.assertEqual(result['changed_wait_intervals'][0]['robot_id'],'synchronized')
        self.assertFalse(any(t>=80. for a,b,t in calls))
        self.assertEqual(result['forecast_pair_checks'][0]['collision_risk_score'],.99)
        self.assertFalse(result['physical_acceptance_claimed'])

    def test_unchanged_late_wait_does_not_expand_the_network_query_set(self):
        result,calls=self.rank(previous_wait=10.)
        self.assertEqual(result['changed_wait_intervals'],[])
        self.assertFalse(any(t>=50. for a,b,t in calls))
        self.assertEqual(result['collision_risk_score'],.01)

if __name__=='__main__':unittest.main()
