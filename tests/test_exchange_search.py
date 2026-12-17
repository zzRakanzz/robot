import json,os,sys,unittest
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import glueplan
from test_paired_hint_schedule import scenario,PointOracle
B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
W=B.parent.parent
with patch.object(sys,'path',[str(B),str(W/'realistic_station_20261104'),*sys.path]):
    from sdk_exchange_search import search_exchanges,advance_critical,splice_motion
    from sdk_exchange_assignment import compile_exchange,exchange_receipt,_motions
    from sdk_exchange_runtime import challenge_exchange
    from compose_current_execution import compose_execution
    from shared_route_common_time import motion_path_id
    from paper_cooperative_runtime import execution_components


def setup():
    c,profile=scenario(False,[])
    c.update(profile_id=profile.profile_id,assignment_id='original')
    master=dict(robot_chains={},pending_final_exits=[],mode_component_ids={},
                robot_estimated_completion_s={},robot_estimated_complete_cycle_s={})
    for r,ops in c['robot_chains'].items():
        master['robot_chains'][r]=[]
        for i,op in enumerate(ops):
            op.update(robot_id=r,order=i+1,static_component={})
            master['mode_component_ids'][op['mode_id']]='initial:'+r
            master['robot_chains'][r].append(dict(robot_id=r,mode_id=op['mode_id'],task_id=op['task_id'],
                                                  seam_id=op['task_id']))
        master['pending_final_exits'].append(dict(robot_id=r))
        final=next(row for row in c['final_exits']if row['robot_id']==r)
        final['task_id']=ops[-1]['task_id']
        for i,air in enumerate([op['incoming_air_path']for op in ops]+[final['path']]):
            q=list(ops[0]['process']['q7'][0]);q[0]+=.005
            air['q7'].insert(1,q)
            air['time_s']=[0.,.5,1.]
            air.update(glue_on=[False]*3,proposal_id='air'+r+str(i))
    receipt=dict(status='complete',assignment_id=c['assignment_id'],profile_id=profile.profile_id,
                 execution_component_run_id=c['run_id'],selected_bridge_path_ids=[],components=[
                 dict(robot_id=r,task_id=t,kind=k,motion_path_id=motion_path_id(r,p),status='passed')
                 for r,k,t,p in _motions(c)])
    ex=compose_execution(c,[],profile,start_delays_s={'A':1.})
    return c,ex,profile,master,receipt


class Exchange(unittest.TestCase):
    def setUp(self):
        ctx=patch.object(sys,'path',[str(B),str(W/'realistic_station_20261104'),*sys.path])
        ctx.start();self.addCleanup(ctx.stop)
        self.c,self.ex,self.profile,self.m,self.receipt=setup()
        self.pairs=[dict(robots=['B','A'],count=8)]
    def search(self,**kwargs):
        return search_exchanges(self.c,self.ex,self.profile,self.pairs,PointOracle(),
                                deadline_s=perf_counter()+10,**kwargs)
    def test_proposals_do_not_claim_qualification(self):
        plans,stats=self.search()
        self.assertTrue(plans)
        self.assertFalse(plans[0]['accepted'])
        self.assertTrue(plans[0]['requires_full_clock'])
        self.assertLess(plans[0]['predicted_Cmax_s'],self.ex['common_clock']['Cmax_s'])
        self.assertEqual(stats['pair'],('A','B'))
        self.assertFalse(self.search(precedences=[('A1','A2'),('B1','B2')])[0])
        self.assertFalse(self.search(precedences=[('A1','C1'),('C1','A1')])[0])
        self.ex['common_clock']['original_events'].reverse()
        with self.assertRaises(ValueError):self.search()
    def test_receipt_is_for_exact_directed_samples_only(self):
        p=self.search()[0][0]
        master,jobs,paths=compile_exchange(self.c,self.m,p,{})
        res=dict(run_id=master['run_id'],assignment_id=master['assignment_id'],
                 planning_profile_id=self.profile.profile_id,scenario_id='toy')
        modes=[o for ops in self.c['robot_chains'].values()for o in ops]
        new=execution_components(res,master,modes,paths)
        def verify(target):
            return exchange_receipt(self.c,target,self.receipt,source_physical={'x':1},current_physical={'x':1})
        result=verify(new)
        self.assertEqual(len(result['components']),20)
        self.assertNotEqual(result['assignment_id'],self.c['assignment_id'])
        self.assertFalse(result['moving_peer_evidence_inherited'])
        for key in ['process','incoming_air_path']:
            altered=deepcopy(new)
            altered['robot_chains'][p['changed_robot']][0][key]['q7'][1][0]+=.0001
            with self.assertRaises(ValueError):verify(altered)
        self.receipt['components'][0]['status']='pending'
        with self.assertRaises(ValueError):verify(new)
    def test_critical_release_and_limits(self):
        p=self.search()[0][0]
        diag=splice_motion(self.c,p['changed_robot'],p['cuts'],window_s=.01,speed_limits=[1.]*7)
        self.assertTrue(all(x['after']['max_speed_ratio']<1 for x in diag['splices']))
        plans,_=advance_critical(self.c,self.profile,p,PointOracle(),deadline_s=perf_counter()+10)
        self.assertFalse(plans)

    def test_close_pass_between_coarse_samples_rejects_release(self):
        p=self.search()[0][0]
        p['start_delays_s']['C']=1.
        p['predicted_Cmax_s']=7.
        p['predicted_all_robot_processing_s']=0.
        def narrow(a,x,b,y):
            # Second stage checks a short dip around 0.4625 s on A.
            rail=y['q7'][0]
            if b=='A' and abs(rail-(-.02+.004625))<1.e-7:
                return dict(status='conflict',lower_bound_m=.006)
            return dict(status='clear',lower_bound_m=.009)
        plans,stats=advance_critical(self.c,self.profile,p,narrow,deadline_s=perf_counter()+10)
        self.assertFalse(plans)
        self.assertTrue(stats['conflicts'])
        self.assertTrue(all(hit['peer']=='A' for hit in stats['conflicts']))
    def test_real_clock_and_child_publication_on_toy_cell(self):
        class TestRanker:
            def order_release_hints(self,c,hints,waits,**kwargs):
                self.hints=hints
                return hints
            def summary(self):return {}
        ranker=TestRanker()
        oracle=PointOracle()
        oracle.derived_certificates=oracle.ignored_derived_history=0
        oracle.recorded_native_anchors=oracle.certificate_context_records=0
        modes=[o for ops in self.c['robot_chains'].values()for o in ops]
        src={v['task_id']:{}for v in modes}
        with TemporaryDirectory()as folder,patch.dict(os.environ,ABB_READONLY_WORKSPACE=str(W)):
            (Path(folder)/'paper_closed_loop').mkdir()
            station=SimpleNamespace(results_dir=Path(folder),paper_physical_components={'x':1},
                original_source=dict(segments=[dict(segment_id=t) for t in src]),
                scenario=SimpleNamespace(profile=self.profile,scenario_id='toy'),
                config=dict(planning_rail_speed_limit_m_s=.35,planning_joint_speed_limits_deg_s=[90]*6))
            parent=dict(run_id=self.c['run_id'],assignment_id='original',planning_profile_id=self.profile.profile_id,
                scenario_id='toy',constraint={},physical_components={'x':1},planning_algorithm_id='test',
                initial_geometry_queries_this_call=0)
            result=challenge_exchange(station,parent,self.c,self.ex,self.receipt,self.m,modes,
                dict(conflict_pairs=self.pairs),dict(physical_components={'x':1},source_task_references=src),
                oracle,ranker,Path(folder),lambda row:None,lambda row:None,perf_counter()+30)
            self.assertTrue(result['joint_verified'])
            path=Path(folder)/'paper_closed_loop'/result['run_id']
            pub=json.loads((path/'publication.json').read_text('utf-8'))
            pair=json.loads((path/'pair_result.json').read_text('utf-8'))
            self.assertEqual(pair['selected_pair_result']['checked_pairs'],6*len(pub['clock']['rows']))
            self.assertEqual(result['assignment_id'],pub['binding']['allocation_assignment_id'])
            self.assertEqual(parent['assignment_id'],'original')
            self.assertFalse(result['physical_execution_authorized'])

