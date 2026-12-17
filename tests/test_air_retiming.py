from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from copy import deepcopy
from time import perf_counter
from unittest.mock import patch
import json,sys,unittest
import numpy as np
import glueplan


class JointClock(unittest.TestCase):
    def setUp(self):
        folder=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with patch.object(sys,'path',[str(folder),*sys.path]):
            from sdk_air_retiming import compress_shared_time
        self.compress=compress_shared_time

    def test_transitive_overlap_and_touch(self):
        def moving(a,b):
            return dict(time_s=[0,a,b,10],q7=[[0],[0],[1],[1]],
                events=[dict(phase='air',start=a,end=b)])
        data={r:moving(i,j)for r,i,j in [('a',1,3),('b',2,5),('c',4,7),('d',7,9)]}
        limits={r:{1:t}for r,t in zip(data,[.5,1.5,2.25,1.])}
        new,info=self.compress(data,limits)
        self.assertEqual(info['groups'],2)
        self.assertAlmostEqual(info['saved_s'],2.5)
        for r,k in zip(data,[.75,.75,.75,.5]):
            t=new[r]['time_s'];orig=data[r]['time_s']
            self.assertAlmostEqual(t[2]-t[1],(orig[2]-orig[1])*k)
            self.assertEqual(new[r]['events'][0]['start'],t[1])
            self.assertEqual(orig[-1],10)
            self.assertEqual(t[-1],7.5)

    def test_protect_overlap_and_reject_infeasible(self):
        a=dict(time_s=[0.,2.],q7=[[0],[1]],events=[dict(phase='glue',start=0.,end=2.)])
        b=dict(time_s=[0.,1.,2.],q7=[[0],[0],[1]],events=[dict(phase='glue',start=1.,end=2.)])
        data=dict(a=a,b=b)
        out,_=self.compress(data,dict(a={0:1},b={1:.5}))
        self.assertEqual(out,data)
        with self.assertRaises(ValueError):self.compress(data,dict(a={0:3},b={1:.5}))
        with self.assertRaises(ValueError):self.compress(data,dict(a={0:float('nan')},b={1:.5}))


class AirRetimingTests(unittest.TestCase):
    def test_outlet_speed_bound_and_wait(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with patch.object(sys,'path',[str(root),*sys.path]):
            from sdk_air_retiming import qualified_outlet_duration
            def arm(radius):
                def xy(q):return radius*np.array([np.cos(q[1]),np.sin(q[1]),0.])
                def point(q):
                    tip=xy(q)+[q[0],0.,0.]
                    return tip+[0.,0.,.05],np.array([0.,0.,1.]),tip
                def jac(q):
                    x,y,_=xy(q)
                    return None,None,np.array([[1.,-y],[0.,x],[0.,0.]]),None
                return SimpleNamespace(joint_count=1,virtual_extension_m=.05,base_zero=np.eye(4),
                    pivots=np.zeros((1,3)),axes=np.array([[0.,0.,1.]]),mount=np.eye(4),
                    physical_tip=np.array([radius,0.,0.]),spray_axis=np.array([0.,0.,1.]),
                    limits_rad=np.array([[-2.,2.]]),rail_bounds=(-2.,2.),rail_sign=1.,
                    process_point=point,point_and_jacobian=jac,transforms=lambda q:[np.eye(4),np.eye(4)])
            def check(arms,end=1.,budget=True):
                return qualified_outlet_duration(arms,[0.,0.],[0.,end],robot_id='moving',rail_speed_m_s=.35,
                    joint_speed_limits_rad_s=[5.],air_tcp_speed_limit_m_s=.5,budget_available=lambda:budget)
            pair={'a':arm(.1),'b':arm(.4)}
            result=check(pair)
            self.assertGreaterEqual(result['duration_s'],.8)
            self.assertGreater(result['duration_s'],check({'a':pair['a']})['duration_s'])
            self.assertEqual(set(result['outlet_certificates']),set(pair))
            self.assertIsNone(check(pair,budget=False))
            with self.assertRaises(ValueError):check(pair,end=0.)

    def test_minimum_port_switches_under_speed_and_mount_constraints(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with patch.object(sys,'path',[str(root),*sys.path]):
            from sdk_air_retiming import minimize_air_port_changes,port_events
            p=dict(tool_symbols=list('BABAC'),source_tool_symbol='A',tool_symbol='C',
                   glue_on=[False]*5,q7=[[i]for i in range(5)],time_s=list(range(5)))
            groups=dict.fromkeys('ABC',1)
            self.assertEqual(port_events(p,p['tool_symbols'])[0]['time_s'],0)
            change=minimize_air_port_changes(p,groups,lambda i,t:True)
            self.assertEqual(len(change['nozzle_selection_events']),1)
            self.assertEqual(change['tool_symbols'][-1],'C')
            self.assertEqual(p['tool_symbols'],list('BABAC'))
            self.assertIsNone(minimize_air_port_changes(p,groups,lambda i,t:False))
            self.assertIsNone(minimize_air_port_changes(p,dict(groups,C=2),self.fail))
            self.assertIsNone(minimize_air_port_changes(dict(p,glue_on=[True]*5),groups,self.fail))
            partial=minimize_air_port_changes(p,groups,lambda i,t:i==2 and t=='A')
            self.assertEqual(partial['tool_symbols'],list('BAAAC'))
            self.assertEqual([e['time_s']for e in partial['nozzle_selection_events']],[0,1,4])

    def test_speed_certificate_uses_registered_joint_count_and_virtual_extension(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with patch.object(sys,'path',[str(root),*sys.path]):
            from retained_air_timing import qualify_retained_air_segment
            for count in(1,3,6,9):
                for extension in(.02,.05):
                    def transforms(q):
                        chain=[]
                        for j in range(count+1):
                            angle=sum(q[1:j+1]);c,s=np.cos(angle),np.sin(angle);T=np.eye(4)
                            T[:3,:3]=[[c,-s,0.],[s,c,0.],[0.,0.,1.]];T[0,3]=q[0];chain.append(T)
                        return chain
                    def point(q):
                        T=transforms(q)[-1];outlet=T[:3,:3]@np.array([.1,0.,0.])+T[:3,3]
                        return outlet+np.array([0.,0.,extension]),np.array([0.,0.,1.]),outlet
                    arm=SimpleNamespace(joint_count=count,virtual_extension_m=extension,base_zero=np.eye(4),
                        pivots=np.zeros((count,3)),axes=np.tile([0.,0.,1.],(count,1)),mount=np.eye(4),
                        physical_tip=np.array([.1,0.,0.]),spray_axis=np.array([0.,0.,1.]),limits_rad=np.array([[-2.,2.]]*count),
                        rail_bounds=(-2.,2.),rail_sign=1.,process_point=point,transforms=transforms)
                    result=qualify_retained_air_segment(arm,[0.]*(count+1),[.01]+[.1/count]*count,1.,
                        robot_id='arbitrary_arm',tool_symbol='arbitrary_port',rail_speed_m_s=.5,
                        joint_speed_limits_rad_s=[1.]*count,air_tcp_speed_limit_m_s=.5,budget_available=lambda:True)
                    self.assertTrue(result['certified']);self.assertEqual(result['binding']['virtual_extension_m'],extension)
                    self.assertEqual(len(result['binding']['arm_parameters']['pivots']),count)

    def test_same_spatial_samples_remain_dense_after_time_reparameterization(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with patch.object(sys,'path',[str(root),*sys.path]):
            from sdk_air_retiming import transport_air_static_receipts
            sampling=dict(dt_s=.025,joint_rad=.01,rail_m=.004)
            identity=lambda r,t,a,b,dt:json.dumps([r,t,a,b,dt])
            a,b=[0.,0.],[.1,.2];key=identity('arm','port',a,b,1.)
            source={key:dict(status='passed',sampling=sampling)}
            path=dict(candidate_kind='qualified_same_geometry_air_retiming',q7=[a,b],time_s=[0.,.5],
                tool_symbol='port',air_timing_certificates=[dict(original_duration_s=1.)])
            change=dict(robot_id='arm',path=path)
            result=transport_air_static_receipts([change],source,identity,sampling=sampling)
            receipt=result[identity('arm','port',a,b,.5)]
            self.assertEqual(receipt['transported_subdivisions'],40)
            self.assertEqual(receipt['current_max_sample_dt_s'],.0125)
            self.assertFalse(receipt['peer_time_verified']);self.assertFalse(receipt['whole_route_accepted'])
            path['q7'][1]=[.2,.2]
            self.assertEqual(transport_air_static_receipts([change],source,identity,sampling=sampling),{})
            path['q7'][1]=b;path['time_s'][-1]=2.
            self.assertEqual(transport_air_static_receipts([change],source,identity,sampling=sampling),{})
    def fixture(self,folder):
        (folder/'station_config.json').write_text(json.dumps(dict(planning_rail_speed_limit_m_s=.5,
            planning_joint_speed_limits_deg_s=[90.]*6,air_tcp_speed_limit_m_s=.5)))
        arm=SimpleNamespace(base_zero=np.eye(4),pivots=np.zeros((6,3)),axes=np.tile([0.,0.,1.],(6,1)),
            mount=np.eye(4),physical_tip=np.zeros(3),spray_axis=np.array([0.,0.,1.]),limits_rad=np.array([[-3.,3.]]*6),
            joint_count=6,virtual_extension_m=.05,
            rail_bounds=(-2.,2.),rail_sign=1.,process_point=lambda q:(np.array([q[0],0.,.05]),None),
            transforms=lambda q:[np.eye(4)for _ in range(6)])
        def path(name):return dict(proposal_id=name,q7=[[v,0,0,0,0,0,0]for v in(0.,.2,.4)],time_s=[0.,2.,4.],
            tool_symbol='outlet',tool_symbols=['outlet']*3,glue_on=[False]*3)
        components=dict(robot_chains={'one':[],'two':[]},final_exits=[dict(robot_id=r,task_id='task',path=path(r))for r in('one','two')])
        execution=dict(common_clock=dict(original_events=[dict(robot_id=r,event_code='EXECUTION_END',time_s=t)for r,t in(('one',10.),('two',20.))]),
            start_delays_s={'one':0.,'two':1.},air_node_waits_s={'two':{'exit:two':{'1':.2}}})
        return SimpleNamespace(root=folder),components,execution,SimpleNamespace(arm=lambda *args:arm)

    def test_actual_speed_bound_retimes_critical_arm_without_changing_geometry_or_wait_pose(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with TemporaryDirectory()as d,patch.object(sys,'path',[str(root),*sys.path]):
            from sdk_air_retiming import propose_qualified_air_retiming
            station,components,execution,source=self.fixture(Path(d));before=deepcopy(components)
            result=propose_qualified_air_retiming(station,components,execution,source,
                settings=dict(rail_speed_m_s=.5,air_speed_m_s=.5),deadline_s=perf_counter()+5.,maximum_paths=1)
        self.assertTrue(result['changed']);self.assertFalse(result['accepted']);self.assertFalse(result['joint_verified'])
        change=result['changes'][0];self.assertEqual(change['robot_id'],'two')
        candidate=change['path'];self.assertEqual(candidate['q7'],before['final_exits'][1]['path']['q7'])
        self.assertEqual(candidate['time_s'],[0.,1.,2.]);self.assertFalse(candidate['body_self_verified'])
        self.assertTrue(all(r['certificate']['certified']for r in candidate['air_timing_certificates']))
        self.assertEqual(result['air_node_waits_s'],execution['air_node_waits_s']);self.assertEqual(components,before)

    def test_batch_timing_serves_both_arms_and_keeps_all_original_nodes(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with TemporaryDirectory()as d,patch.object(sys,'path',[str(root),*sys.path]):
            from sdk_air_retiming import propose_qualified_air_retiming
            station,components,execution,source=self.fixture(Path(d))
            result=propose_qualified_air_retiming(station,components,execution,source,
                settings=dict(rail_speed_m_s=.5,air_speed_m_s=.5),deadline_s=perf_counter()+5.)
        self.assertEqual({c['robot_id']for c in result['changes']},{'one','two'})
        self.assertTrue(all(c['path']['source_node_indices']==[0,1,2]for c in result['changes']))
        self.assertFalse(result['joint_verified'])

    def test_phase_repair_uses_actual_processing_intervals_for_varied_robot_counts(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with patch.object(sys,'path',[str(root),*sys.path]):
            from sdk_air_retiming import propose_retiming_phase_hints
            for count in(2,3,5):
                old=[];new=[]
                for i in range(count):
                    for rows,start in((old,10.+i*.2),(new,4.+(count-i)*.5)):
                        data=dict(robot_id='arm_'+str(i),seam_id='curve_'+str(i),owner_id='mode_'+str(i),tool_symbol='port')
                        rows.extend([dict(data,event_code='DISPENSE_START',time_s=start,sequence=3*i),
                            dict(data,event_code='DISPENSE_END',time_s=start+4.,sequence=3*i+1),
                            dict(data,event_code='EXECUTION_END',time_s=start+10.,sequence=3*i+2)])
                source=dict(common_clock=dict(original_events=old,clock_sha256='source_clock'))
                target=dict(common_clock=dict(original_events=new))
                hints=propose_retiming_phase_hints(source,target,minimum_overlap_s=3.)
                self.assertTrue(hints)
                self.assertEqual(set(hints[0]['start_delays_s']),{'arm_'+str(i)for i in range(count)})
                self.assertTrue(all(h['source']['predicted_all_robot_processing_s']>=3. for h in hints))
                self.assertTrue(all(h['source']['requires_new_all_pair_check']and not h['source']['accepted']for h in hints))
                from reservation_progress_feedback import select_processing_feedback_seed
                hint=hints[0];tasks=hint['source']['selected_tasks']
                components=dict(run_id='current_run',profile_id='current_profile',robot_chains={r:[dict(
                    task_id=t['task_id'],mode_id=t['mode_id'],tool_symbol=t['tool_symbol'])]for r,t in tasks.items()},
                    start_delay_hints_s=[hint['start_delays_s']],start_delay_hint_sources=[hint['source']])
                trial=dict(candidate_index=0,phase='start_delay_hint',Cmax_s=hint['source']['predicted_Cmax_s'],
                    start_delays_s=hint['start_delays_s'],air_node_waits_s={},
                    repair_source=dict(start_delay_hint_index=0),pair_result=dict(status='conflict',witness=dict(time_s=.5)),
                    target_processing_alignment=dict(relative_start_times_preserved=True),
                    processing_overlap=dict(all_robots_processing_s=hint['source']['predicted_all_robot_processing_s']))
                seed=select_processing_feedback_seed(components,dict(trials=[trial]),minimum_overlap_s=3.)
                self.assertIsNotNone(seed);self.assertFalse(seed['acceptance_inherited'])
                new[1]['time_s']+=.1
                with self.assertRaises(ValueError):propose_retiming_phase_hints(source,target,minimum_overlap_s=3.)

    def test_additional_actual_task_group_can_offer_a_longer_common_processing_window(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with patch.object(sys,'path',[str(root),*sys.path]):
            from sdk_air_retiming import propose_retiming_phase_hints
            old=[];new=[];selected={}
            for i,r in enumerate(('a','b')):
                for name,duration,source_start,target_start in(('short',4.,10.+i*.2,4.+i*.5),('long',6.,25.+i*8.,16.+i*.1)):
                    data=dict(robot_id=r,seam_id=name+r,owner_id='mode'+name+r,tool_symbol='port')
                    for rows,start in((old,source_start),(new,target_start)):
                        rows.extend([dict(data,event_code='DISPENSE_START',time_s=start,sequence=len(rows)),
                            dict(data,event_code='DISPENSE_END',time_s=start+duration,sequence=len(rows)+1)])
                    if name=='long':selected[r]=dict(task_id=name+r,mode_id='mode'+name+r)
                for rows,at in((old,60.+i),(new,30.+i)):
                    rows.append(dict(robot_id=r,event_code='EXECUTION_END',time_s=at,sequence=len(rows)))
            hints=propose_retiming_phase_hints(dict(common_clock=dict(original_events=old,clock_sha256='parent')),
                dict(common_clock=dict(original_events=new)),minimum_overlap_s=3.,
                processing_groups=[dict(selected_tasks=selected,phase_start_s={'a':10.,'b':10.})])
            extra=[h for h in hints if h['source']['anchor_origin']=='numeric_processing_group']
            self.assertTrue(extra);self.assertGreaterEqual(extra[0]['source']['predicted_all_robot_processing_s'],6.-1e-8)
            self.assertFalse(extra[0]['source']['joint_verified'])

    def test_tight_axis_limit_or_expired_budget_cannot_claim_shorter_timing(self):
        root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
        with TemporaryDirectory()as d,patch.object(sys,'path',[str(root),*sys.path]):
            from sdk_air_retiming import propose_qualified_air_retiming
            station,components,execution,source=self.fixture(Path(d))
            for cap,deadline in((.01,perf_counter()+5.),(.5,perf_counter()-1.)):
                result=propose_qualified_air_retiming(station,components,execution,source,
                    settings=dict(rail_speed_m_s=cap,air_speed_m_s=.5),deadline_s=deadline)
                self.assertFalse(result['changed']);self.assertEqual(result['changes'],[])

if __name__=='__main__':unittest.main()
