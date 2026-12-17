"""Registered E1 equivalence at the two station-level model inputs. No station or CAD."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch
import sys
import unittest
import numpy as np
import glueplan
from glueplan.shift_forecast import station_ranker, forecast_shift, reservation_forecast

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from feedback_ranker import FeedbackRanker
    from temporal_reservation_policy import make_temporal_proposal_ranker
    from temporal_reservation_ranker import arm_descriptor
    import sdk_group_retiming
    import sdk_split_windows

class Setup:
    robot_ids=('lead','peer')
    def __init__(self,signs):
        self.signs=signs
        self.data=dict(world_from_workpiece_m=np.eye(4).tolist(),
            robots={r:dict(e1_world_displacement_per_m=[s,0.,0.],source_initial_tool_symbol='spray')
                    for r,s in zip(self.robot_ids,signs)})
    def to_dict(self):return self.data
    def e(self,r,x):
        i=self.robot_ids.index(r)
        return x if self.signs[i]<0 else .75-x
    def rail_interval(self,r):
        return tuple(sorted(self.e(r,x) for x in (-1.,2.)))
    def initial_q7(self,r):return [self.e(r,.25)]+[0.]*6
    def load_arm(self,r,tool):
        s=self.signs[self.robot_ids.index(r)]
        return Arm(s,0. if s<0 else -.75,self.robot_ids.index(r))
    def policy(self):
        return make_temporal_proposal_ranker(self,self)

@dataclass
class Arm:
    rail_sign:float
    zero:float
    y:float
    rail_bounds:tuple=()
    joint_count=6
    virtual_extension_m=.05
    axes=((0.,0.,1.),)*6
    pivots=((.1,.1,.1),)*6
    @property
    def axis_bounds(self):
        return np.array([self.rail_bounds]+[(-3.,3.)]*6)
    def transforms(self,q):
        v=np.eye(4)
        v[:3,3]=[self.zero+self.rail_sign*q[0],self.y,0.]
        return [v]*7
    def process_point_from_chain(self,chain):
        xyz=chain[-1][:3,3].copy()
        return xyz+[.05,0.,0.],np.array([1.,0.,0.]),xyz

def features(setup):
    e=lambda x:[setup.e('lead',x)]+[0.]*6
    grad=(-setup.signs[0])*.25
    plane=dict(gradient=[grad]+[.2]*6,gap_m=.01,required_m=.004,body_shift_m=.001,
               activated_only_by_lookahead=False)
    return dict(source_q7=e(.25),target_q7=e(.375),
        prediction=dict(q7=e(.3125),selected_constraint_jacobians=[plane],eligible=True,kind='offset'),
        axis_limits=[setup.rail_interval('lead')]+[(-3.,3.)]*6,axis_resolution=[.01]*7,axis_speeds=[1.]*7)

def predict(setup):
    ranker=setup.policy()
    history=[]
    for i in range(8):
        def state(r):
            return dict(q7=np.array([setup.e(r,.25+i/64)]+[.125]*6),
                        phase='transfer',glue_on=False,tool_symbol='spray')
        history.append(dict(time_s=i*.1,robot_a='lead',robot_b='peer',
                            state_a=state('lead'),state_b=state('peer')))
    norm=ranker._normalizer('lead','peer')
    q=history[0]['state_a']['q7'].copy()
    x=ranker.model.predict(history,ranker.describe,**norm)
    np.testing.assert_array_equal(q,history[0]['state_a']['q7'])
    return x['collision_risk_score'],ranker


class FleetReference(unittest.TestCase):
    def paths(self,setup,crop):
        paths={}
        for r,stop in zip(setup.robot_ids,(1.5,-.5)):
            poses=[[setup.e(r,x)]+[0.]*6 for x in (.25,stop,.125)]
            paths[r]=dict(time_s=list(range(3-crop)),q7=poses[crop:],events=[
                dict(start=i-crop,end=i+1-crop,phase=phase,tool='spray')
                for i,phase in enumerate(('air','glue')) if i>=crop])
        return paths

    def ranker(self,setup):
        with patch.object(sys,'path',[str(B),*sys.path]):
            return station_ranker(setup,setup.load_arm)

    def forecast(self,setup,crop):
        ranker=self.ranker(setup)
        paths=self.paths(setup,crop)
        before=deepcopy(paths)
        with patch.object(ranker.model,'score_features',wraps=ranker.model.score_features) as score:
            result=forecast_shift(paths,setup.robot_ids,1.75-crop+ranker.model.forecast_horizon_s,
                                  ranker,sample_s=.0625)
        self.assertEqual(before,paths)
        self.assertEqual(score.call_count,1)
        return result['collision_risk_score'],score.call_args.args[0]

    def test_window_uses_initial_carriages_even_if_first_scored_before_full_clock(self):
        setup=Setup((-1,-1))
        expected,features=self.forecast(setup,1)
        # At t=1 the two carriage centres differ by 2 m along X. The
        # registered centres are only 1 m apart, entirely along Y.
        axes,mask,context,valid=features
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(axes[-1,:,0,1],[-.5,.5])
        np.testing.assert_array_equal(axes[-1,:,0,0],[-.21875,.28125])
        for signs in ((-1,-1),(1,-1),(-1,1),(1,1)):
            with self.subTest(signs=signs):
                actual,other=self.forecast(Setup(signs),0)
                for x,y in zip(features,other):
                    np.testing.assert_array_equal(x,y)
                self.assertEqual(expected,actual)

    def test_registered_world_rotation_and_translation_leave_fleet_features_unchanged(self):
        # A half turn about Z changes both world rail signs, but the
        # controller still encodes increasing E1 along workpiece -X.
        world=np.diag([-1.,-1.,1.,1.])
        world[:3,3]=[2.,-2.,1.]
        class TransformedArm(Arm):
            def transforms(self,q):
                base=world.copy()
                base[:3,3]+=world[:3,:3]@np.array([-q[0],self.y,0.])
                return [base]*7
            def process_point_from_chain(self,chain):
                xyz=chain[-1][:3,3].copy()
                axis=chain[-1][:3,0]
                return xyz+.05*axis,axis,xyz
        setup=Setup((-1,-1))
        setup.data['world_from_workpiece_m']=world.tolist()
        for row in setup.data['robots'].values():
            row['e1_world_displacement_per_m']=[1.,0.,0.]
        setup.load_arm=lambda r,t:TransformedArm(1.,0.,setup.robot_ids.index(r))
        expected,features=self.forecast(Setup((-1,-1)),1)
        actual,other=self.forecast(setup,1)
        for x,y in zip(features,other):
            np.testing.assert_allclose(x,y,atol=1.e-7,rtol=0.)
        self.assertAlmostEqual(expected,actual,places=6)

    def test_invalid_registration_never_scores_a_shift_or_reservation(self):
        for axis in (None,[0.,1.,0.],[1.,0.,0.]):
            setup=Setup((-1,-1))
            setup.data['robots']['peer']['e1_world_displacement_per_m']=axis
            ranker=self.ranker(setup)
            self.assertTrue(ranker.disabled_reason)
            paths=self.paths(setup,0)
            self.assertIsNone(forecast_shift(paths,setup.robot_ids,1.,ranker))
            self.assertIsNone(reservation_forecast(ranker)(paths,setup.robot_ids,1.))
            self.assertEqual(ranker.model.forward_calls,0)

    def test_idle_peer_uses_its_registered_initial_outlet(self):
        setup=Setup((-1,-1))
        setup.data['robots']['peer']['source_initial_tool_symbol']='parked-75'
        ranker=self.ranker(setup)
        paths=self.paths(setup,0)
        paths['peer']=dict(time_s=[0.,2.],q7=[setup.initial_q7('peer')]*2,
                           events=[dict(start=0.,end=2.,phase='hold',tool=None)])
        with patch.object(ranker,'score_commands',wraps=ranker.score_commands) as call:
            forecast_shift(paths,setup.robot_ids,1.8,ranker)
        rows=call.call_args.args[0]
        self.assertEqual(len(rows),8)
        for row in rows:
            self.assertEqual(row['state_b']['tool_symbol'],'parked-75')
            self.assertEqual(row['state_a']['tool_symbol'],'spray')
        self.assertIsNone(paths['peer']['events'][0]['tool'])

class RegisteredAxes(unittest.TestCase):
    graph=B/'neural_feedback/air_feedback_ranker.npz'

    def test_station_contact_order_does_not_rewrite_points_or_gradients(self):
        original=Setup((-1,-1))
        expected=FeedbackRanker(self.graph).predict(features(original))['ordering_score']
        for setup in (original,Setup((1,-1))):
            ranker=FeedbackRanker.for_station(self.graph,setup.data,'lead')
            x=features(setup)
            before=deepcopy(x)
            choices=[x['prediction']]
            actual,log=ranker.rank_actions(x,x['source_q7'],x['target_q7'],choices)
            self.assertEqual(expected,log['scores_in_original_order'][0]['ordering_score'])
            self.assertIs(actual[0],choices[0])
            self.assertEqual(x,before)

    def test_per_arm_encoder_direction_and_origin(self):
        expected,normal=predict(Setup((-1,-1)))
        state=dict(q7=[.25]+[0.]*6,tool_symbol='spray')
        native=arm_descriptor(normal.arms['lead','spray'],state)
        encoded=normal.describe('lead',state)
        for k in native:np.testing.assert_array_equal(native[k],encoded[k])
        for signs in ((-1,1),(1,-1),(1,1)):
            value,renamed=predict(Setup(signs))
            self.assertEqual(expected,value)
            self.assertEqual(renamed.reversed_e1,{r for r,s in zip(Setup.robot_ids,signs) if s>0})

    def test_unsupported_axis_keeps_physical_order_without_fake_scores(self):
        for axis in (None,[0.,1.,0.],[0.,0.,0.]):
            station=Setup((-1,-1))
            station.data['robots']['lead']['e1_world_displacement_per_m']=axis
            graph=FeedbackRanker.for_station(self.graph,station.data,'lead')
            self.assertTrue(graph.disabled_reason)
            decisions=[dict(eligible=True),dict(eligible=False)]
            self.assertEqual(graph.rank_actions({},[],[],decisions),(decisions,None))
            ranker=station.policy()
            self.assertTrue(ranker.summary()['disabled_reason'])
            hints=[{'n':2},{'n':1}]
            self.assertEqual(ranker.order_release_hints({},hints,{},completion_bound_s=3.),hints)
            self.assertEqual(ranker.summary()['commanded_pair_windows'],0)

    def test_conflicting_physical_axis_disables_only_temporal_ranking(self):
        station=Setup((-1,-1))
        station.data['robots']['lead']['e1_world_displacement_per_m']=[1.,0.,0.]
        self.assertIn('FK',station.policy().disabled_reason)

    def test_unranked_site_preserves_first_physical_candidate(self):
        station=Setup((-1,-1))
        del station.data['robots']['lead']['e1_world_displacement_per_m']
        ranker=station.policy()
        choices=[{'lead':dict(time_s=t)} for t in (1.,2.)]
        proposal=dict(group=['lead'],start_delays_s={'lead':0.},changes=[(0.,1.,[(0.,2.,choices)])])
        with patch.object(sdk_group_retiming,'add_wait') as add:
            _,trace=sdk_group_retiming.choose_sites(proposal,{}, {},None,ranker)
            self.assertEqual(trace[0]['selected'],0)
            self.assertIsNone(trace[0]['alternatives'][0]['score'])
            add.assert_called_once_with({},'lead',choices[0]['lead'],1.)
        self.assertEqual(ranker.windows,0)

    def test_disabled_ranking_still_checks_alternative_sites(self):
        station=Setup((-1,-1))
        del station.data['robots']['lead']['e1_world_displacement_per_m']
        ranker=station.policy()
        options=[dict(time_s=t,air_source_node_index=i,air_owner_id='owner') for i,t in enumerate((1.,2.))]
        visits=[]
        def oracle(r,pose,peer,other):
            idx=pose['air_source_node_index']
            visits.append(idx)
            return dict(status='clear' if idx else 'conflict',lower_bound_m=.02 if idx else 0.)
        records=(None,dict(lead=10.,peer=10.),lambda r,t:dict(time_s=t),None)
        with patch.object(sys,'path',[str(B),*sys.path]), \
             patch.object(sdk_split_windows,'controls_for',return_value=({},[(2.,'lead',0.,options)])), \
             patch.object(sdk_split_windows,'locations',return_value=options), \
             patch.object(sdk_split_windows,'variant',return_value={}), \
             patch('compose_current_execution.compose_execution',return_value={}), \
             patch('sdk_exchange_search._order_events',return_value=records):
            _,trace=sdk_split_windows.select_split_site({},[],{}, {},{},station,ranker,oracle,float('inf'))
        self.assertEqual(trace[0]['selected'],1)
        self.assertEqual(trace[0]['order'],[0,1])
        self.assertEqual(0,visits[0])
        self.assertTrue(all(x==1 for x in visits[1:]))
        self.assertGreater(len(visits),2)
        self.assertEqual(ranker.windows,0)

