"""Transfer repair and common-clock proposals on changing rosters."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

class ReleaseRepair(unittest.TestCase):
    def setUp(self):
        paths=patch.object(sys,'path',[str(B),*sys.path])
        paths.start()
        self.addCleanup(paths.stop)
        from sdk_air_refinement import rebase_releases,return_shortcut,advance_reserved_peers
        self.advance=advance_reserved_peers
        self.rebase=rebase_releases
        self.shortcut=return_shortcut

    def test_no_transfer_without_adjacent_operations(self):
        for chain in ([],[{'task_id':'single'}]):
            components=dict(robot_chains={'a':chain,'b':[]})
            self.assertIsNone(self.shortcut(components,dict(common_clock={}),None,None))

    def test_exit_anchor_and_wait(self):
        from sdk_air_refinement import shorten_withdrawal
        q=[[0.,0.,.5],[.5,.2,1.],[.1,.1,0.],[.3,.2,0.],[.6,.4,0.]]
        path=dict(q7=q,time_s=[0.,2.,4.,5.,6.],glue_on=[False]*5,
            tool_symbols=['a','b','b','b','b'],proposal_id='registered')
        c=dict(final_exits=[dict(robot_id='arm',task_id='job',path=path)])
        e=dict(common_clock=dict(original_events=[dict(robot_id='arm',event_code='EXECUTION_END',time_s=8.)]),
               start_delays_s={'arm':0.})
        args=(c,e,lambda *args:.8,lambda *args:dict(valid=True))
        self.assertIsNone(shorten_withdrawal(*args,lambda t:t))
        same=lambda t:'shared'
        changed=shorten_withdrawal(*args,same)
        row=changed['changes'][0]
        self.assertEqual(row['role'],'final_exit')
        self.assertEqual(row['path']['q7'],[q[0],*q[2:]])
        self.assertEqual(row['path']['tool_symbols'],['a','b','b','b'])
        self.assertEqual(row['path']['nozzle_selection_events'][0]['time_s'],.8)
        self.assertFalse(changed['joint_verified'])
        self.assertIsNone(shorten_withdrawal(c,e,args[2],lambda *a:dict(valid=False),same))
        e['air_node_waits_s']={'arm':{'exit:arm':{'1':.1}}}
        self.assertIsNone(shorten_withdrawal(*args,same))
        self.assertEqual(c['final_exits'][0]['path'],path)
        self.assertEqual(len(path['q7']),5)

    def test_noncritical_peer_can_skip_outlet_cycle_only_on_same_mount(self):
        q=lambda x:[float(x)]+[0.]*6
        path=dict(q7=[q(1),q(3),q(0),q(2)],time_s=[0.,2.,5.,7.],
                  glue_on=[False]*4,tool_symbols=['tip','side','tip','tip'],proposal_id='old')
        plan=dict(robot_chains={'fast':[dict(incoming_air_path=dict(q7=[q(0)])),
              dict(incoming_air_path=path,task_id='next')], 'delayed':[]})
        e=dict(common_clock=dict(original_events=[dict(robot_id=r,event_code='EXECUTION_END',time_s=t)
                for r,t in [('fast',10.),('delayed',14.)]]),start_delays_s={'fast':0.,'delayed':8.})
        args=(plan,e,lambda r,x,y,k:abs(x[0]-y[0]),lambda *args:dict(valid=True))
        self.assertIsNone(self.shortcut(*args,mount_for=lambda k:k))
        out=self.shortcut(*args,mount_for=lambda k:'shared')
        self.assertEqual(out['changes'][0]['path']['q7'],[q(1),q(2)])
        self.assertEqual(out['changes'][0]['path']['nozzle_selection_events'],[])
        self.assertFalse(out['joint_verified'])
        self.assertEqual(path['tool_symbols'],['tip','side','tip','tip'])
        e['air_node_waits_s']={'fast':{'air:fast:next':{'2':.1}}}
        self.assertIsNone(self.shortcut(*args,mount_for=lambda k:'shared'))

    def test_advance_only_later_limiting_peer(self):
        def events(ends):
            return dict(original_events=[dict(robot_id=r,event_code='EXECUTION_END',time_s=t)
                        for r,t in zip('abc',ends)])
        old=dict(common_clock=events([10.,11.,15.]),start_delays_s=dict(a=0.,b=2.,c=6.))
        target=events([6.,9.,9.])
        hint,=self.advance(target,old)
        self.assertEqual(hint['start_delays_s'],dict(a=0.,b=2.,c=2.))
        self.assertEqual(hint['source']['predicted_Cmax_s'],11.)
        self.assertFalse(hint['source']['inherited_acceptance'])
        self.assertEqual(self.advance(events([10.,9.,9.]),old),[])
        old['air_node_waits_s']={'b':{'transfer':{'1':.7}}}
        self.assertEqual(self.advance(target,old),[])

    def test_retime_after_transfer(self):
        for count in (2,4,6):
            robots=['machine_'+str(i) for i in range(count)]
            parent=dict(start_delays_s={r:float(i+3)for i,r in enumerate(robots)})
            clock=dict(original_events=[dict(robot_id=r,time_s=t,event_code=k)
               for r in robots for t,k in [(0.,'DISPENSE_START'),(.5,'DISPENSE_END'),(1.,'EXECUTION_END')]])
            starts={r:.1 for r in robots}
            trial=dict(start_delays_s=starts,candidate_index=7,pair_result=dict(status='sampled_pair_clear',all_pairs_checked=True))
            proposed=self.rebase(clock,parent,[trial])
            self.assertEqual(proposed[-1]['start_delays_s'],starts)
            for hint in proposed:
                self.assertFalse(hint['source']['inherited_acceptance'])
                self.assertAlmostEqual(hint['source']['predicted_Cmax_s'],1.1)
            self.assertEqual(self.rebase(clock,parent,[dict(trial,pair_result={'status':'conflict'})]),[])
            self.assertEqual(self.rebase(clock,parent,[dict(trial,air_node_waits_s={robots[-1]:{'x':{'2':1.}}})]),[])
            self.assertEqual(self.rebase(clock,parent,[dict(trial,start_delays_s={})]),[])
            self.assertEqual(self.rebase(clock,parent,[dict(trial,pair_result=dict(status='sampled_pair_clear',all_pairs_checked=False))]),[])

    def test_no_return_keeps_tool_event_and_wait(self):
        q=lambda v:[v,.2,.3,.4,.5,.6,.7]
        transfer=dict(q7=[q(1.),q(1.2),q(2.),q(0.),q(1.4)],time_s=[0.,.25,1.5,3.7,5.4],
                      glue_on=[False]*5,tool_symbols=['A','B','B','B','B'],proposal_id='old',tool_symbol='B')
        c=dict(robot_chains={'a':[dict(task_id='a1',incoming_air_path=dict(q7=[q(0.)])),
            dict(task_id='a2',incoming_air_path=transfer)]})
        before=deepcopy(c)
        e=dict(common_clock=dict(original_events=[dict(robot_id='a',event_code='EXECUTION_END',time_s=12.)]),
               start_delays_s={'a':0.},air_node_waits_s={'a':{'air:a:a2':{'4':.4}}})
        duration=lambda r,x,y,t:abs(x[0]-y[0])
        visits=[]
        def accept(r,x,y,dt,t):
            visits.append((r,x,y,t))
            return dict(valid=True)
        self.assertIsNone(self.shortcut(c,e,duration,lambda *args:dict(valid=False)))
        result=self.shortcut(c,e,duration,accept)
        self.assertEqual(visits,[('a',q(1.2),q(1.4),'B')])
        self.assertEqual(c,before)
        self.assertFalse(result['joint_verified'])
        self.assertEqual(result['air_node_waits_s']['a']['air:a:a2'],{'2':.4})
        path=result['changes'][0]['path']
        self.assertEqual(path['tool_symbols'],['A','B','B'])
        self.assertEqual(path['nozzle_selection_events'][0]['time_s'],.25)
        self.assertFalse(any(path['glue_on']))
        e['air_node_waits_s']['a']['air:a:a2']['3']=.1
        self.assertIsNone(self.shortcut(c,e,duration,accept))
        e['air_node_waits_s']={}
        transfer['glue_on'][3]=True
        self.assertIsNone(self.shortcut(c,e,duration,accept))

