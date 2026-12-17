"""Check local release bracketing and reservation-credit conservation."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys,unittest
from types import SimpleNamespace
import glueplan
B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

class TemporalWaitExchangeTests(unittest.TestCase):
    def test_measured_release_uses_relative_peer_motion_not_whole_operation_end(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from temporal_wait_exchange import probe_local_release
            samples=[]
            def oracle(a,sa,b,sb):
                samples.append((a,sa,b,sb))
                # The opposing arm clears this pose after 0.42 seconds,
                # though its whole transfer continues for another 19 seconds.
                t=sa['q7'][0]if a=='peer'else sb['q7'][0]
                return dict(status='clear'if t>=5.42 else'conflict')
            witness=dict(robot_a='arm',robot_b='peer',time_s=5.,
                state_a=dict(q7=[99.]),state_b=dict(q7=[5.]))
            found=probe_local_release(witness,'arm','peer',lambda r,t:dict(q7=[t]),oracle,end_s=25.)
            self.assertGreaterEqual(found['observed_clear_time_s'],5.42)
            self.assertLess(found['observed_clear_time_s'],5.45)
            self.assertTrue(all(sa['q7']==[99.]for a,sa,b,sb in samples))
            self.assertTrue(found['full_motion_verification_required'])
            self.assertLessEqual(found['pair_queries'],22)

    def test_no_observed_clearance_does_not_report_a_release(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from temporal_wait_exchange import probe_local_release
            w=dict(robot_a='a',robot_b='b',time_s=0.,state_a={},state_b={})
            self.assertIsNone(probe_local_release(w,'a','b',lambda r,t:{},
                lambda *args:dict(status='conflict'),end_s=1.))

    def test_unknown_geometry_cannot_supply_clearance(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from temporal_wait_exchange import probe_local_release
            w=dict(robot_a='a',robot_b='b',time_s=0.,state_a={},state_b={})
            self.assertIsNone(probe_local_release(w,'a','b',lambda r,t:{},
                lambda *args:dict(status='unresolved'),end_s=1.))

    def test_wait_credit_preserves_processing_arrival_and_initial_release(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from temporal_wait_exchange import exchange_future_wait
            events=[dict(robot_id='a',event_code='WAIT_START',time_s=t,
                air_owner_id=owner,air_source_node_index=index,glue_on=on)
                for t,owner,index,on in[(1.,'early',0,False),(8.,'entry',4,False),
                                        (12.,'entry',9,False),(15.,'process',0,True)]]
            waits={'a':{'early':{'0':2.},'entry':{'4':1.,'9':4.},'process':{'0':5.}}}
            before=deepcopy(waits)
            credit=exchange_future_wait(events,waits,'a',after_s=5.,before_s=20.,amount_s=2.5)
            self.assertEqual(waits,before)
            changed=credit['air_node_waits_s'];changed['a']['early']['0']+=2.5
            def duration(w):return sum(t for owners in w.values()for nodes in owners.values()for t in nodes.values())
            self.assertEqual(duration(changed),duration(before))
            self.assertEqual(changed['a']['entry'],{'4':0.,'9':2.5})
            self.assertEqual(changed['a']['process'],before['a']['process'])
            # The same pre-process motion plus the same total waiting arrives
            # at the original processing time; the initial release is untouched.
            release=3.;motion=11.
            self.assertEqual(release+motion+duration(changed),release+motion+duration(before))

    def test_insufficient_future_credit_keeps_original_waits(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from temporal_wait_exchange import exchange_future_wait
            w={'a':{'entry':{'4':2.}}};before=deepcopy(w)
            e=[dict(robot_id='a',event_code='WAIT_START',time_s=8.,glue_on=False,
                    air_owner_id='entry',air_source_node_index=4)]
            self.assertIsNone(exchange_future_wait(e,w,'a',after_s=5.,before_s=7.,amount_s=1.))
            self.assertIsNone(exchange_future_wait(e,w,'a',after_s=5.,before_s=10.,amount_s=3.))
            self.assertEqual(w,before)

    def test_actual_composer_keeps_all_process_events_after_wait_exchange(self):
        with patch.object(sys,'path',[str(B),*sys.path]):
            from temporal_wait_exchange import exchange_future_wait
            from compose_current_execution import compose_execution
            q=lambda x:[x,0.,0.,0.,0.,0.,0.]
            path=lambda xs,ts:dict(q7=[q(x)for x in xs],time_s=ts,tool_symbol='port45')
            c=dict(run_id='commands',robot_chains={},final_exits=[])
            for r in('arm_a','arm_b','arm_c'):
                c['robot_chains'][r]=[dict(task_id='curve_'+r,mode_id='mode_'+r,tool_symbol='port45',
                    incoming_air_path=path([0.,.1,.2,.3],[0.,1.,4.,5.]),
                    process=path([.3,.4],[0.,2.]))]
                c['final_exits'].append(dict(robot_id=r,path=path([.4,0.],[0.,3.])))
            p=SimpleNamespace(profile_id='station',initial_q7=lambda r:tuple(q(0.)),
                to_dict=lambda:dict(robots={r:dict(source_initial_tool_symbol='port45')for r in c['robot_chains']}))
            waits={'arm_a':{'air:arm_a:curve_arm_a':{'2':6.}}}
            original=compose_execution(c,[],p,air_node_waits_s=waits,events_only=True)
            moved=exchange_future_wait(original['original_events'],waits,'arm_a',
                after_s=2.,before_s=11.,amount_s=1.5)['air_node_waits_s']
            moved['arm_a']['air:arm_a:curve_arm_a']['1']=1.5
            changed=compose_execution(c,[],p,air_node_waits_s=moved,events_only=True)
            process=lambda out:[(e['robot_id'],e['event_code'],e['time_s'],e['q7'],e['tool_symbol'])
                for e in out['original_events']if e['event_code'].startswith('DISPENSE_')]
            self.assertEqual(process(original),process(changed))
            self.assertEqual(original['Cmax_s'],changed['Cmax_s'])
            starts=lambda out:[(e['robot_id'],e['time_s'],e['q7'])for e in out['original_events']
                if e['event_code']=='EXECUTION_START']
            self.assertEqual(starts(original),starts(changed))
            self.assertNotEqual(original['original_events'],changed['original_events'])

if __name__=='__main__':unittest.main()
