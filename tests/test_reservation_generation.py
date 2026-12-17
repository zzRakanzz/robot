"""Numerical reservation search must not stall an already available action."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from test_existing_wait_relocation import fixture,compose_execution,_state
import reservation_progress_feedback as core


class ReservationGenerationTests(unittest.TestCase):
    def test_ranked_action_reaches_consumer_before_exhausting_next_generator(self):
        parent=dict(clock_sha256='parent',Cmax_s=10.,pair_result=dict(witness=dict(robot_a='a',robot_b='b',time_s=5.)))
        events=[dict(robot_id=r,event_code='PATH_SAMPLE',owner_id='air:'+r,air_source_node_index=0,time_s=1.,sequence=i)
            for i,r in enumerate(('a','b'))]
        def proposals(*args,only_yielding_robot=None,**kwargs):
            r=only_yielding_robot
            if r=='b':return
            for index in range(8):
                yield dict(index=index,repair_source=dict(yielding_robot=r,wait_owner='air:'+r,wait_node=0,
                    numeric_Cmax_s=10.,extra_wait_s=0.,gate_rank=index))
            raise AssertionError('The next numerical scan ran before the ranked action was delivered')
        with patch.object(core,'original_events',return_value=events),patch.object(core,'proposed_repairs',side_effect=proposals):
            generator=core.balanced_proposed_repairs({},SimpleNamespace(),parent,{},cmax_upper_s=10.,attempts={})
            self.assertEqual(next(generator)['index'],0)
            generator.close()

    def test_selected_node_completion_bound_precedes_whole_clock_composition(self):
        components,profile,trial,target,_=fixture(3)
        trial['air_node_waits_s']={};trial['start_delays_s']['arm1']=2.
        raw=compose_execution(components,[],profile,start_delays_s=trial['start_delays_s'],events_only=True)
        witness=trial['pair_result']['witness'];witness['time_s']=3.9
        for side,r in(('a','arm0'),('b','arm1')):
            witness['state_'+side]=_state(raw['command_chains'][r]['original_clock_nodes'],3.9)
        for r in target:
            target[r]['seed_process_start_s']=next(e['time_s']for e in raw['original_events']
                if e['robot_id']==r and e['event_code']=='DISPENSE_START')
        before=deepcopy(trial)
        with patch.object(core,'compose_execution',wraps=compose_execution)as compose:
            list(core.proposed_repairs(components,profile,trial,target,cmax_upper_s=10.525,only_yielding_robot='arm0'))
        self.assertGreaterEqual(compose.call_count,1)
        for call in compose.call_args_list:
            self.assertEqual(call.kwargs.get('air_node_waits_s',{}).get('arm0',{}).get('air:arm0:tarm0',{}).get('0',0.),0.)
        self.assertEqual(trial,before)

    def test_generation_checkpoint_can_stop_before_any_event_reconstruction(self):
        components,profile,trial,target,_=fixture(3)
        def checkpoint():raise TimeoutError('generation budget')
        with patch.object(core,'compose_execution')as compose:
            with self.assertRaisesRegex(TimeoutError,'generation budget'):
                list(core.proposed_repairs(components,profile,trial,target,cmax_upper_s=20.,checkpoint=checkpoint))
            compose.assert_not_called()

    def test_hold_delta_algebra_matches_full_event_composition_across_task_boundaries(self):
        for count in(2,3,5):
            components,profile,trial,target,raw=fixture(count)
            for r,chain in components['robot_chains'].items():
                prefix=deepcopy(chain[0]);prefix.update(task_id='prefix'+r,mode_id='prefix_mode'+r)
                prefix['process']=dict(q7=[prefix['incoming_air_path']['q7'][-1],prefix['incoming_air_path']['q7'][0]],time_s=[0.,.5])
                chain.insert(0,prefix)
            raw=compose_execution(components,[],profile,start_delays_s=trial['start_delays_s'],
                air_node_waits_s=trial['air_node_waits_s'],events_only=True)
            nodes={(e['robot_id'],e['owner_id'],e['air_source_node_index']):e['sequence']for e in raw['original_events']
                if e['event_code']=='PATH_SAMPLE'and'air_source_node_index'in e}
            targets={r:next(e['sequence']for e in raw['original_events']if e['robot_id']==r and
                e['seam_id']=='t'+r and e['event_code']=='DISPENSE_START')for r in target}
            # Includes an air endpoint/process start at the same physical time,
            # earlier transfer waits and a wait occurring only after processing.
            after=deepcopy(trial['air_node_waits_s'])
            after['arm0']['air:arm0:tarm0']={}
            after['arm0']['air:arm0:prefixarm0']={'2':.7}
            after['arm0']['exit:arm0']={'0':.3}
            actual=compose_execution(components,[],profile,start_delays_s=trial['start_delays_s'],
                air_node_waits_s=after,events_only=True)
            ends,starts=core.wait_timing_changes(nodes,targets,trial['air_node_waits_s'],after)
            for r in target:
                when=lambda ex,code:next(e['time_s']for e in ex['original_events']if e['robot_id']==r
                    and e['event_code']==code and(code=='EXECUTION_END'or e['seam_id']=='t'+r))
                self.assertAlmostEqual(when(actual,'DISPENSE_START')-when(raw,'DISPENSE_START'),starts.get(r,0.))
                self.assertAlmostEqual(when(actual,'EXECUTION_END')-when(raw,'EXECUTION_END'),ends.get(r,0.))


if __name__=='__main__':unittest.main()
