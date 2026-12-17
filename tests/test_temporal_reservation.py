from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import sys,unittest
import numpy as np
import glueplan
from glueplan.temporal import TemporalReservationRanker,encode_history

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
sys.path.insert(0,str(B))
import reservation_progress_feedback as core
sys.path.pop(0)


class TemporalTests(unittest.TestCase):
 def test_variable_intervals_and_padding_for_different_axis_counts(self):
  history,describe=self.fixture()[:2]
  rows=history[:3]
  rows[1]['time_s']=0.
  rows[2]['time_s']=.25
  axes,mask,ctx,valid=encode_history(rows,describe,origin_world_m=[0,0,0],length_scale_m=2.)
  self.assertEqual(valid.tolist(),[False]*5+[True]*3)
  self.assertTrue(np.all(axes[-2,:,:,7]==0.))
  np.testing.assert_allclose(axes[-1,0,:4,7],np.arcsinh(.01/2/.25))
  np.testing.assert_allclose(axes[-1,1,:,7],np.arcsinh(.02/2/.25))
  self.assertFalse(mask[-1,0,4:].any())
  self.assertAlmostEqual(ctx[-1,-1],np.log1p(.25))

 def fixture(self):
  history=[dict(time_s=.1*i,robot_a='a',robot_b='b',state_a=dict(q7=[.01*i]*4,tool_symbol='a',glue_on=False,phase='hold'),
      state_b=dict(q7=[.02*i]*8,tool_symbol='b',glue_on=True,phase='process'))for i in range(8)]
  def describe(robot,state,shift=None):
   q=np.asarray(state['q7']);n=len(q);offset=np.zeros(3)if shift is None else np.asarray(shift)
   xyz=np.column_stack((np.arange(n)*.1,q,np.zeros(n)))+offset
   return dict(q=q,bounds=np.tile([-1.,1.],(n,1)),axis_points_m=xyz,axis_directions=np.tile([0.,0.,1.],(n,1)),
       prismatic=np.r_[1.,np.zeros(n-1)],process_point_m=xyz[-1]+[0,0,.05],outlet_m=xyz[-1],spray_axis=np.array([0.,0.,1.]),virtual_extension_m=.05)
  return history,describe

 def test_variable_axis_rosters(self):
  h,d=self.fixture();f=encode_history(h,d,origin_world_m=[0,0,0],length_scale_m=2.)
  self.assertEqual(f[0].shape,(8,2,8,12));self.assertTrue(np.all(f[1][:,0].sum(1)==4));self.assertTrue(np.all(f[1][:,1].sum(1)==8))

 def test_coordinates_and_labels(self):
  h,d=self.fixture();a=encode_history(h,d,origin_world_m=[0,0,0],length_scale_m=2.)
  for row in h:
   row['answer']=dict(status='conflict',lower_bound_m=-1)
   for s in('a','b'):row['state_'+s].update(seam_id='not_an_input',owner_id='not_an_input')
  shift=np.array([10.,-2.,3.]);b=encode_history(h,lambda r,s:d(r,s,shift),origin_world_m=shift,length_scale_m=2.)
  for x,y in zip(a,b):np.testing.assert_allclose(x,y,atol=1e-6)

 def test_exported_model_pair_and_axis_invariance(self):
  model=TemporalReservationRanker(B/'neural_temporal/temporal_ranker.npz');h,d=self.fixture()
  a=encode_history(h,d,origin_world_m=[0,0,0],length_scale_m=2.);value=model.score_features(a)
  self.assertEqual(model.forecast_horizon_s,.3);self.assertFalse(value['physical_acceptance_claimed'])
  swapped=(a[0][:,[1,0]],a[1][:,[1,0]],a[2],a[3]);padded=(np.pad(a[0],((0,0),(0,0),(0,3),(0,0))),np.pad(a[1],((0,0),(0,0),(0,3))),a[2],a[3])
  for f in(swapped,padded):self.assertAlmostEqual(value['collision_risk_score'],model.score_features(f)['collision_risk_score'],places=6)
  self.assertEqual(model.forward_calls,3)

 def test_registered_reference_removes_world_rotation(self):
  h,d=self.fixture();a=encode_history(h,d,origin_world_m=[0,0,0],length_scale_m=2.)
  theta=.7;R=np.array([[np.cos(theta),-np.sin(theta),0.],[np.sin(theta),np.cos(theta),0.],[0.,0.,1.]])
  translation=np.array([3.,-4.,2.])
  def transformed(robot,state):
   row=d(robot,state)
   for name in('axis_points_m','process_point_m','outlet_m'):row[name]=row[name]@R.T+translation
   for name in('axis_directions','spray_axis'):row[name]=row[name]@R.T
   return row
  b=encode_history(h,transformed,origin_world_m=translation,length_scale_m=2.,reference_rotation_world=R)
  for x,y in zip(a,b):np.testing.assert_allclose(x,y,atol=1e-6)
  model=TemporalReservationRanker(B/'neural_temporal/temporal_ranker.npz')
  self.assertAlmostEqual(model.score_features(a)['collision_risk_score'],model.score_features(b)['collision_risk_score'],places=6)

 def test_neural_score_changes_real_proposal_order(self):
  parent=dict(clock_sha256='parent',Cmax_s=10.,pair_result=dict(witness=dict(robot_a='a',robot_b='b',time_s=5.)))
  events=[dict(robot_id=r,event_code='PATH_SAMPLE',owner_id='air:'+r,air_source_node_index=0,time_s=1.,sequence=i)for i,r in enumerate(('a','b'))]
  def proposals(*args,only_yielding_robot=None,**kwargs):
   r=only_yielding_robot
   for name,risk in(('high',.9),('low',.1)):
    yield dict(label=r+name,risk=risk,repair_source=dict(yielding_robot=r,wait_owner='air:'+r,wait_node=0,numeric_Cmax_s=12.,extra_wait_s=2.,gate_rank=0))
  calls=[]
  def rank(components,source,proposal):calls.append(proposal['label']);return dict(collision_risk_score=proposal['risk'])
  with patch.object(core,'original_events',return_value=events),patch.object(core,'proposed_repairs',side_effect=proposals):
   ordered=list(core.balanced_proposed_repairs({},SimpleNamespace(),parent,{},cmax_upper_s=15.,attempts={},proposal_ranker=rank))
  self.assertTrue(calls);self.assertTrue(ordered[0]['label'].endswith('low'))
  self.assertEqual(ordered[0]['repair_source']['backtrack_time_s'],4.)

 def test_policy_cache_binds_robot_roles_and_witness_time(self):
  self._exercise_policy(5.,check_cache=True)

 def test_outer_request_counts_shared_ranker_once(self):
  with patch.object(sys,'path',[str(B),*sys.path]):
   from temporal_reservation_policy import summarize_temporal_rankers
   sample=dict(ranked_proposals=3,cached_proposals=2,commanded_pair_windows=81,
      ranking_wall_s=.2,model_sha256='model')
   ranker=SimpleNamespace(summary=lambda:sample)
   summary=summarize_temporal_rankers([ranker,ranker])
   self.assertEqual(summary['ranker_instances'],1)
   self.assertEqual(summary['model_forward_calls'],81)
   self.assertEqual(summary['ranked_proposals'],3)
   self.assertEqual(summarize_temporal_rankers([])['model_forward_calls'],0)

 def test_policy_masks_missing_startup_history(self):
  self._exercise_policy(.05,check_cache=False)

 def test_trained_network_orders_retimed_release_hints_before_any_geometry_queries(self):
  with patch.object(sys,'path',[str(B),*sys.path]):
   import temporal_reservation_policy as policy
   h,describe=self.fixture()
   ranker=policy.TemporalProposalRanker(B/'neural_temporal/temporal_ranker.npz',SimpleNamespace(robot_ids=('a','b')),lambda *args:None)
   ranker.describe=describe;ranker._normalizer=lambda a,b:dict(origin_world_m=[0,0,0],length_scale_m=2.)
   def compose(*args,start_delays_s,**kwargs):
    chains={}
    for r,s in(('a','a'),('b','b')):
     events=[dict(deepcopy(h[0]['state_'+s]),time_s=0.,event_code='EXECUTION_START',
      seam_id=None,owner_id='initial_'+r,sequence=-1)]
     for i,(at,code)in enumerate(((0.,'AIR_MOVE_START'),(2.,'DISPENSE_START'),(3.,'DISPENSE_END'),(4.,'EXECUTION_END'))):
      events.append(dict(deepcopy(h[i*2]['state_'+s]),time_s=at+start_delays_s[r],event_code=code,
       seam_id='curve_'+r,owner_id='mode_'+r,sequence=i))
     chains[r]=dict(original_clock_nodes=events)
    return dict(command_chains=chains,original_events=[],Cmax_s=4.+max(start_delays_s.values()))
   hints=[dict(start_delays_s={'a':delay,'b':0.},source=dict(source_clock_sha256='parent',
    selected_tasks={r:dict(task_id='curve_'+r,mode_id='mode_'+r)for r in('a','b')}))for delay in(0.,1.)]
   with patch.object(policy,'compose_execution',side_effect=compose),patch(
      'current_verified_playback.component_command_fingerprint',return_value='current_commands'):
    ordered=ranker.order_release_hints({},hints,{},completion_bound_s=10.)
    self.assertEqual({id(h)for h in ordered},{id(h)for h in hints})
    scores=[v['source']['temporal_neural_ranking']['expected_search_priority']for v in ordered]
    self.assertEqual(scores,sorted(scores))
    self.assertTrue(all(not v['source']['temporal_neural_ranking']['physical_acceptance_claimed']for v in ordered))
    self.assertTrue(all(v['source']['temporal_neural_ranking']['sampled_pair_windows']>0 for v in ordered))
    self.assertEqual(ranker.summary()['ranked_proposals'],2)
    ranker.order_release_hints({},hints,{},completion_bound_s=10.)
    self.assertEqual(ranker.summary()['cached_proposals'],2)

 def _exercise_policy(self,at,check_cache):
  with patch.object(sys,'path',[str(B),*sys.path]):
   import temporal_reservation_policy as policy
   h,describe=self.fixture()
   ranker=policy.TemporalProposalRanker(B/'neural_temporal/temporal_ranker.npz',
      SimpleNamespace(robot_ids=('a','b')),lambda *args:None)
   ranker.describe=describe
   ranker._normalizer=lambda a,b:dict(origin_world_m=[0,0,0],length_scale_m=2.)
   chains={r:dict(original_clock_nodes=[dict(deepcopy(h[i]['state_'+s]),time_s=t,owner_id='air:'+r)
      for i,t in((0,0.),(7,10.))])for r,s in(('a','a'),('b','b'))}
   raw=dict(original_events=[],command_chains=chains,Cmax_s=10.)
   parent=dict(clock_sha256='actual_parent')
   proposal=dict(start_delays_s={},air_node_waits_s={},repair_source=dict(yielding_robot='a',
      reserved_robot='b',actual_counterexample=dict(time_s=at)))
   with patch.object(policy,'compose_execution',return_value=raw):
    first=ranker({},parent,deepcopy(proposal))
    self.assertFalse(first['physical_acceptance_claimed'])
    self.assertEqual(first['parent_clock_sha256'],'actual_parent')
    self.assertTrue(all(t>=.3 for t in first['forecast_target_times_s']))
    forecasts=first['forecast_pair_checks']
    self.assertEqual(len(forecasts),first['sampled_pair_windows'])
    self.assertEqual([f['collision_risk_score']for f in forecasts],
        sorted((f['collision_risk_score']for f in forecasts),reverse=True))
    ranker({},parent,deepcopy(proposal))
    self.assertEqual(ranker.summary()['ranked_proposals'],1)
    self.assertEqual(ranker.summary()['cached_proposals'],1)
    if check_cache:
     changed=deepcopy(proposal);changed['repair_source'].update(yielding_robot='b',reserved_robot='a')
     ranker({},parent,changed)
     changed=deepcopy(proposal);changed['repair_source']['actual_counterexample']['time_s']=at+.2
     ranker({},parent,changed)
     self.assertEqual(ranker.summary()['ranked_proposals'],3)

if __name__=='__main__':unittest.main()
