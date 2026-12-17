"""A noncritical arm can retime after a completed common-processing group."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys,unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

def fixture(*,future_group=False,own_finish=80.,peer_finish=100.,idle=False,count=4):
    robots=tuple('arm'+str(i)for i in range(count));events=[];chains={}
    for index,robot in enumerate(robots):
        end=own_finish if index==0 else peer_finish if index==1 else 100.
        target=30. if future_group else 1.
        nodes=[]
        def add(at,code,task=None,position=None,**extra):
            x=(10.*index if position is None else position)
            node=dict(robot_id=robot,time_s=at,event_code=code,seam_id=task,q7=[x,0.,0.,0.,0.,0.,0.],
                tool_symbol='port',glue_on=code=='DISPENSE_START',owner_id='owner:'+str(task),phase='air',**extra)
            nodes.append(node);events.append(node)
        add(0.,'PATH_SAMPLE',position=-2. if index==0 else .5 if index==1 else 20.)
        if index<2 or not idle:
            add(target,'DISPENSE_START','target:'+robot,position=-2. if index==0 else .5 if index==1 else 20.)
            add(target+1.,'DISPENSE_END','target:'+robot,position=-2. if index==0 else .5 if index==1 else 20.)
        if index==0:
            add(4.,'PATH_SAMPLE','blocked',position=-1.,air_owner_id='entry',air_source_node_index=0)
            add(5.,'PATH_SAMPLE','blocked',position=0.,air_owner_id='entry',air_source_node_index=1)
            add(5.,'DISPENSE_START','blocked',position=0.)
            add(6.,'DISPENSE_END','blocked',position=1.)
        elif index==1:
            add(7.9,'AIR_MOVE_START',position=.5)
            add(8.,'AIR_MOVE_END',position=10.)
        if future_group and index<2:
            for at in(9.,24.,29.):add(at,'PATH_SAMPLE',air_owner_id='peer_entry',air_source_node_index=int(at))
        add(end,'EXECUTION_END',position=1. if index==0 else 10.*index)
        nodes.sort(key=lambda e:e['time_s']);chains[robot]=dict(original_clock_nodes=nodes,completion_time_s=end)
    raw=dict(original_events=events,command_chains=chains,Cmax_s=100.)
    targets={r:dict(task_id='target:'+r,mode_id='target_mode:'+r,tool_symbol='port')for i,r in enumerate(robots)if i<2 or not idle}
    components=dict(robot_chains={r:[dict(task_id='blocked',incoming_air_path=dict(time_s=[0.,1.]))]if r=='arm0'else[]for r in robots})
    parent=dict(start_delays_s={r:0. for r in robots},air_node_waits_s={},clock_sha256='exact_input',
        pair_result=dict(witness=dict(robot_a='arm0',robot_b='arm1',state_a=dict(seam_id='blocked'),state_b=dict(seam_id='peer_idle'))))
    return raw,targets,components,parent,SimpleNamespace(robot_ids=robots)

class ArrivalChainSlackTests(unittest.TestCase):
    def search(self,**options):
        raw,targets,components,parent,profile=fixture(**options);records=[]
        # Independent one-dimensional point geometry: the original arm0
        # process crosses arm1, which subsequently clears the shared region.
        def pair(a,sa,b,sb):
            distance=abs(sa['q7'][0]-sb['q7'][0])
            return dict(status='clear'if distance>.1 else'conflict',lower_bound_m=distance)
        before=deepcopy((raw,targets,components,parent))
        with patch.object(sys,'path',[str(B),*sys.path]):
            import sdk_arrival_feedback as feedback
            with patch.object(feedback,'compose_execution',return_value=raw):
                proposals=feedback.arrival_feedback_proposals(components,profile,parent,targets,
                    makespan_bound_s=100.,pair_check=pair,on_record=records.append,stop=lambda:False)
        self.assertEqual((raw,targets,components,parent),before)
        return proposals,records

    def test_equal_global_bound_keeps_a_noncritical_post_group_arrival(self):
        for count in (3,4,5):
            proposals,records=self.search(count=count)
            self.assertTrue(proposals);self.assertTrue(records)
            p=proposals[0]
            self.assertEqual(p['common_target_shift_s'],0.)
            self.assertEqual(set(p['air_node_waits_s']),{'arm0'})
            self.assertLessEqual(p['predicted_Cmax_s'],100.)
            self.assertGreater(p['arrival_observation']['delay_s'],0.)
            self.assertTrue(p['requires_new_all_pair_check']);self.assertFalse(p['joint_verified'])

    def test_a_critical_translated_peer_still_blocks_future_group_delay(self):
        proposals,records=self.search(future_group=True)
        self.assertEqual(proposals,[]);self.assertEqual(records,[])

    def test_a_critical_affected_arm_does_not_gain_invented_slack(self):
        proposals,records=self.search(own_finish=100.)
        self.assertEqual(proposals,[]);self.assertEqual(records,[])

    def test_an_idle_critical_arm_does_not_move_with_the_processing_group(self):
        proposals,records=self.search(future_group=True,peer_finish=80.,idle=True)
        self.assertTrue(proposals);self.assertTrue(records)
        p=proposals[0]
        self.assertGreater(p['common_target_shift_s'],0.)
        self.assertEqual(set(p['air_node_waits_s']),{'arm0','arm1'})
        self.assertLessEqual(p['predicted_Cmax_s'],100.)
        self.assertFalse(p['accepted']);self.assertFalse(p['joint_verified'])

if __name__=='__main__':unittest.main()
