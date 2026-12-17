"""Common retiming must encode the identical joint curve and process times."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from math import ulp
from types import SimpleNamespace
import sys, unittest
import glueplan
sys.path.insert(0, str(Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'))
from compose_current_execution import compose_execution
from sdk_joint_air_clock import joint_air_time_map, encode_joint_air_time_map, mapped_time, transport_joint_air_static_receipt
from shared_route_common_time import _state, motion_path_id
import current_verified_playback
sys.path.pop(0)


def fixture(count=3):
    robots=['arm'+str(i) for i in range(count)]
    q=lambda x:[x,0.,0.]
    def air(name,a,b,duration):
        return dict(proposal_id=name,q7=[q(a),q(b)],time_s=[0.,duration],tool_symbol='outlet')
    chains={r:[dict(task_id='t'+r,robot_id=r,mode_id='m'+r,order=0,tool_symbol='outlet',
        process=dict(q7=[q(1.),q(1.5)],time_s=[0.,2.]),incoming_bridge_id=None,
        incoming_air_path=air('entry'+r,0.,1.,4.+i))] for i,r in enumerate(robots)}
    components=dict(run_id='test',assignment_id='assignment',profile_id='profile',robot_chains=chains,
        final_exits=[dict(robot_id=r,task_id='t'+r,path=air('exit'+r,1.5,0.,6.)) for r in robots])
    profile=SimpleNamespace(profile_id='profile',initial_q7=lambda r:q(0.),
        to_dict=lambda:dict(robots={r:dict(source_initial_tool_symbol='outlet') for r in robots}))
    delays={r:float(i) for i,r in enumerate(robots)}
    waits={robots[0]:{'air:'+robots[0]+':t'+robots[0]:{'0':1.25}}}
    raw=compose_execution(components,[],profile,start_delays_s=delays,air_node_waits_s=waits,events_only=True)
    execution=dict(common_clock=dict(original_events=raw['original_events'],Cmax_s=raw['Cmax_s'],
        clock_sha256='source',command_clock_sha256='commands'),
        native_request=dict(assignment=dict(robot_chains=raw['command_chains'])),
        start_delays_s=delays,air_node_waits_s=waits)
    return components,profile,execution


class JointAirClockTests(unittest.TestCase):
    def test_repeated_retiming_keeps_near_coincident_motion_at_positive_absolute_time(self):
        components,profile,execution=fixture(2)
        components['robot_chains']['arm0'][0]['process']['time_s']=[0.,256.]
        path=components['robot_chains']['arm1'][0]['incoming_air_path']
        path.update(q7=[[0.,0.,0.],[1.-ulp(1.),0.,0.],[1.,0.,0.]],
            time_s=[0.,4.,4.+ulp(304.)])
        delays={'arm0':0.,'arm1':300.};waits={}
        rounded=0
        for iteration in range(2):
            raw=compose_execution(components,[],profile,start_delays_s=delays,air_node_waits_s=waits,events_only=True)
            execution=dict(common_clock=dict(original_events=raw['original_events'],Cmax_s=raw['Cmax_s'],
                clock_sha256='source'+str(iteration),command_clock_sha256='commands'+str(iteration)),
                native_request=dict(assignment=dict(robot_chains=raw['command_chains'])),
                start_delays_s=delays,air_node_waits_s=waits)
            tm=joint_air_time_map(execution,lambda *args:dict(certified=True),deadline_s=perf_counter()+5.)
            proposal=encode_joint_air_time_map(components,execution,tm)
            actual=compose_execution(proposal['components'],[],profile,start_delays_s=proposal['start_delays_s'],
                air_node_waits_s=proposal['air_node_waits_s'],events_only=True)
            for chain in actual['command_chains'].values():
                for a,b in zip(chain['original_clock_nodes'],chain['original_clock_nodes'][1:]):
                    self.assertTrue(a['time_s']!=b['time_s']or a['q7']==b['q7'])
            for change in proposal['changes']:
                encoding=change['path']['joint_time_encoding']
                rounded+=encoding['rounded_motion_intervals']
                self.assertTrue(encoding['all_source_poses_retained'])
                self.assertLess(encoding['added_duration_s'],1e-8)
            self.assertEqual(proposal['components']['robot_chains']['arm0'][0]['process']['time_s'],[0.,256.])
            components=proposal['components'];delays=proposal['start_delays_s'];waits=proposal['air_node_waits_s']
        self.assertGreater(rounded,0)

    def source_static(self,components):
        rows=[]
        for robot,chain in components['robot_chains'].items():
            for op in chain:
                for kind,path in (('process',dict(op['process'],tool_symbol=op['tool_symbol'])),('incoming_air',op['incoming_air_path'])):
                    rows.append(dict(kind=kind,robot_id=robot,task_id=op['task_id'],status='passed',motion_path_id=motion_path_id(robot,path)))
        for op in components['final_exits']:
            rows.append(dict(kind='final_exit',robot_id=op['robot_id'],task_id=op['task_id'],status='passed',motion_path_id=motion_path_id(op['robot_id'],op['path'])))
        return dict(status='complete',execution_component_run_id=components['run_id'],profile_id=components['profile_id'],components=rows)

    def test_recomposed_commands_preserve_every_arm_at_the_same_progress(self):
        for count in (2,3,5):
            components,profile,execution=fixture(count);before=deepcopy(components)
            tm=joint_air_time_map(execution,lambda *args:dict(certified=True),deadline_s=perf_counter()+5.)
            proposal=encode_joint_air_time_map(components,execution,tm)
            actual=compose_execution(proposal['components'],[],profile,
                start_delays_s=proposal['start_delays_s'],air_node_waits_s=proposal['air_node_waits_s'],events_only=True)
            self.assertLess(actual['Cmax_s'],execution['common_clock']['Cmax_s'])
            self.assertAlmostEqual(actual['Cmax_s'],tm['proposed_Cmax_s'],places=10)
            for r,chain in actual['command_chains'].items():
                original=execution['native_request']['assignment']['robot_chains'][r]['original_clock_nodes']
                # Includes points inside affine segments and inside node waits.
                for i in range(301):
                    old_t=execution['common_clock']['Cmax_s']*i/300
                    a=_state(original,old_t);b=_state(chain['original_clock_nodes'],mapped_time(tm,old_t))
                    for x,y in zip(a['q7'],b['q7']):self.assertAlmostEqual(x,y,places=10)
                    # Event identities at roundoff-sensitive boundaries are
                    # checked separately below; open intervals have same IO.
                op=proposal['components']['robot_chains'][r][0]
                self.assertEqual(op['process'],components['robot_chains'][r][0]['process'])
                on=next(e['time_s']for e in actual['original_events']if e['robot_id']==r and e['event_code']=='DISPENSE_START')
                off=next(e['time_s']for e in actual['original_events']if e['robot_id']==r and e['event_code']=='DISPENSE_END')
                self.assertAlmostEqual(off-on,2.)
            self.assertEqual(components,before)
            self.assertFalse(proposal['accepted']);self.assertFalse(proposal['joint_verified'])

    def test_static_transport_requires_complete_identical_spatial_partition(self):
        components,_,execution=fixture()
        tm=joint_air_time_map(execution,lambda *args:dict(certified=True),deadline_s=perf_counter()+5.)
        target=encode_joint_air_time_map(components,execution,tm)['components']
        receipt=self.source_static(components)
        def transport(value,physical='scene'):
            return transport_joint_air_static_receipt(components,value,receipt,
                source_physical='scene',current_physical=physical,source_reference='source_static_receipt.json')
        result=transport(target)
        self.assertEqual(result['status'],'complete');self.assertEqual(result['geometry_queries'],0)
        self.assertFalse(result['moving_peer_evidence_inherited'])
        with self.assertRaises(ValueError):transport(target,'other_scene')
        for mutate in ('point','partition','tool','time','process'):
            value=deepcopy(target);op=value['robot_chains']['arm0'][0];path=op['incoming_air_path']
            if mutate=='point':path['q7'][1][0]+=.01
            elif mutate=='partition':path['joint_time_source_segments'][0]['start_fraction']=.1
            elif mutate=='tool':path['tool_symbols'][0]='other_tool'
            elif mutate=='time':path['time_s'][1]+=50.
            else:op['process']['time_s'][-1]+=1.
            with self.assertRaises(ValueError,msg=mutate):transport(value)

    def test_small_air_savings_require_all_arms_and_full_speed_receipts(self):
        _,_,execution=fixture(2)
        tip=lambda r,t,q:(q[0],0.,0.)
        def plan(allowed):
            def check(robot,tool,a,b,duration):
                return dict(certified=allowed and duration>=abs(a[0]-b[0])/.26)
            return joint_air_time_map(execution,check,deadline_s=perf_counter()+5.,
                    motion_limits=((.26,1.,1.),tip,1.))
        ok=plan(True)
        self.assertTrue(any(.95<f<1. for f in ok['fractions']))
        blocked=plan(False)
        self.assertTrue(all(not r['qualified'] for r in blocked['speed_certificates'] if r['arm_receipts']))
        for a,b,f in zip(ok['source_times_s'],ok['source_times_s'][1:],ok['fractions']):
            for chain in execution['native_request']['assignment']['robot_chains'].values():
                ns=chain['original_clock_nodes']
                if _state(ns,a)['glue_on']:
                    self.assertEqual(f,1.)

    def test_tip_bound_uses_active_outlet_and_fastest_moving_peer(self):
        from sdk_joint_air_clock import _motion_fractions
        p=lambda x:dict(q7=[x,0.],tool_symbol='side')
        interval=dict(start_s=0.,end_s=1.,states={'a':(p(0.),p(.1)),'b':(p(0.),p(.45))})
        def tip(r,t,q):
            self.assertEqual(t,'side')
            return (2*q[0],0.,0.)
        self.assertAlmostEqual(_motion_fractions(interval,(1.,1.),tip,1.)[0],.91)
        self.assertEqual(_motion_fractions(interval,(1.,1.),tip,.9),())
        self.assertEqual(_motion_fractions(interval,(.4,1.),tip,2.),())

    def test_slowest_moving_arm_controls_the_shared_interval(self):
        _,_,execution=fixture(2)
        seen=[]
        def qualify(robot,tool,a,b,dt):
            seen.append(robot)
            return dict(certified=robot!='arm1')
        tm=joint_air_time_map(execution,qualify,deadline_s=perf_counter()+5.)
        nodes=execution['native_request']['assignment']['robot_chains']
        for a,b,f in zip(tm['source_times_s'],tm['source_times_s'][1:],tm['fractions']):
            arm1=nodes['arm1']['original_clock_nodes']
            if _state(arm1,a)['q7']!=_state(arm1,b)['q7']:self.assertEqual(f,1.)
        self.assertIn('arm1',seen)

    def test_uniform_time_map_does_not_copy_unrelated_peer_nodes(self):
        components,_,execution=fixture(4)
        tm=joint_air_time_map(execution,lambda *args:dict(certified=False),deadline_s=0.)
        for change in encode_joint_air_time_map(components,execution,tm)['changes']:
            self.assertEqual(change['original_node_count'],change['node_count'])

    def test_budget_end_leaves_unexamined_intervals_unchanged(self):
        _,_,execution=fixture()
        tm=joint_air_time_map(execution,lambda *args: self.fail('deadline must stop qualification'),deadline_s=0.)
        self.assertEqual(tm['shortened_interval_count'],0)
        self.assertAlmostEqual(tm['proposed_Cmax_s'],tm['original_Cmax_s'])

    def test_rejects_changed_source_and_never_claims_collision_clearance(self):
        components,_,execution=fixture()
        tm=joint_air_time_map(execution,lambda *args:dict(certified=True),deadline_s=perf_counter()+5.)
        execution['common_clock']['clock_sha256']='changed'
        with self.assertRaises(ValueError):encode_joint_air_time_map(components,execution,tm)
        self.assertFalse(tm['accepted']);self.assertFalse(tm['joint_verified'])


if __name__=='__main__':unittest.main()
