from glueplan._engine.workspace.abb_planner_release.backend.paper_contact_feedback import air_anchors,checked_air_bridge
import unittest
import numpy as np
from glueplan._engine.workspace.abb_planner_release.backend.paper_contact_feedback import connect_air_frontier,repair_air_chord


class AirRecoveryTests(unittest.TestCase):
    def test_rail_aligned_fallback_changes_entry_without_moving_carriage(self):
        path=[[0.,0.],[.1,.1],[.2,.2]]
        targets=[[.1,.01*i]for i in range(10)]
        rows=list(air_anchors({'a':path},targets,[.004,.01],limit=5))
        self.assertEqual(len(rows),5)
        self.assertEqual(len(set((i,j)for _,i,j,_ in rows)),5)
        self.assertTrue(all(abs(path[i][0]-targets[j][0])<=.004 for _,i,j,d in rows[3:]))

    def test_missing_region_can_reuse_anchor_at_another_target(self):
        choices=list(air_anchors({'only':[[0.]]},[[0.],[.5],[1.]],[.01],limit=3))
        self.assertEqual([j for _,_,j,_ in choices],[0,1,2])

    def test_entry_regions_follow_axis_distance_not_sample_density(self):
        paths={'a':[[0.],[.02],[.04],[.6],[1.]]}
        dense=[[0.],[.02],[.04],[.05],[.06],[.07],[.6],[1.]]
        choices=list(air_anchors(paths,dense,[.0001],limit=3))
        self.assertEqual([j for _,_,j,_ in choices],[0,6,7])

    def test_axis_gap_uses_connected_nodes_only_and_recomputes_after_bridge(self):
        from glueplan._engine.workspace.abb_planner_release.backend.retained_air_graph import RetainedAirGraph
        def edge(a,b):
            return dict(robot_id='A',q7=[a,b],time_s=[0.,1.])
        graph=RetainedAirGraph([edge([0,0],[1,0]),edge([3,0],[4,0])])
        graph.configure_tasks([],{'A':dict(q7=[0,0]),'B':dict(q7=[3,0])})
        graph.component('B',[3,0])
        graph.component('A',[3,0])
        path=[[4,4],[3,1],[4,0]]
        self.assertEqual(graph.initial_gap_s('A',path,[2,1]),1.)
        self.assertEqual(graph.initial_gap_s('A',path,[1,1]),2.)
        graph.add_edge(edge([1,0],[3,0]))
        self.assertEqual(graph.initial_gap_s('A',path,[2,1]),0.)

    def test_reserve_and_duplicated_anchors(self):
        paths={'a':[[.01,0],[.02,0]],'b':[[.01,0],[.5,0]]}
        found=list(air_anchors(paths,[[0,0]],[.004,.01]))
        self.assertEqual([(k,i)for k,i,j,d in found],[('a',0),('b',1),('a',1)])

    def test_reverse_preserves_order(self):
        out=checked_air_bridge([0,0],[.04,0],reverse=True,subdivisions=lambda x,y:4,
            repair_gap_m=.002,**self.options())
        self.assertEqual(out['status'],'static_pass')
        self.assertEqual(out['q7'][0],[0,0])
        self.assertEqual(out['q7'][-1],[.04,0])

    def test_no_unchecked_motion_on_contact(self):
        opts=self.options()
        opts['observe']=lambda q:dict(valid=abs(q[0]-.009)>.00001)
        out=checked_air_bridge([0,0],[.018,0],reverse=False,subdivisions=lambda x,y:4,
            repair_gap_m=.002,max_repairs=0,**opts)
        self.assertEqual(out['status'],'interior_blocked')
        self.assertEqual(out['q7'],[])

    def options(self):
        return dict(bounds=[[-1,1],[-1,1]],axis_resolution=[.004,.01],
            observe=lambda q:dict(valid=True),diagnose=lambda v:[],gap_at=lambda m,q:q[1],
            budget_available=lambda:True,planning_gap_m=.002)

    def test_reduced_step_restarts_from_last_valid_posture(self):
        seen=[]
        def observe(q):
            seen.append(q[0])
            return dict(valid=abs(q[0]-.018)>.0001)
        opts=dict(self.options(),observe=observe,diagnose=lambda z:[dict(reference_q7=np.zeros(2))])
        result=connect_air_frontier([0.,0.],[.06,0.],max_updates=1,**opts)
        self.assertEqual(result['step_reductions'],1)
        self.assertAlmostEqual(seen[1],.009)
        self.assertEqual(result['q7'][-1],[.06,0.])
        self.assertFalse(result['accepted'])
        blocked=checked_air_bridge([0.,0.],[.06,0.],reverse=False,subdivisions=lambda a,b:400,
            repair_gap_m=.002,max_repairs=0,**opts)
        self.assertNotEqual(blocked['status'],'static_pass')
        self.assertEqual(blocked['q7'],[])

    def test_long_transfer_obeys_axis_resolution_and_explicit_budget(self):
        opts=self.options()
        start=[-1.,-.95];end=[1.,.95]
        old=connect_air_frontier(start,end,max_steps=95,**opts)
        self.assertEqual(old['status'],'step_limit')
        self.assertGreater(old['remaining_scaled_distance'],20)
        new=connect_air_frontier(start,end,**opts)
        self.assertEqual(new['status'],'proposed')
        self.assertGreater(new['straight_steps'],95)
        self.assertEqual(new['remaining_scaled_distance'],0)
        delta=np.diff(new['q7'],axis=0)/(4.5*np.asarray(opts['axis_resolution']))
        self.assertLessEqual(np.max(np.linalg.norm(delta,axis=1)),1.+1e-9)
        self.assertFalse(new['accepted'])
        opts['budget_available']=lambda:False
        stopped=checked_air_bridge(start,end,reverse=True,subdivisions=lambda a,b:3,
            repair_gap_m=.002,**opts)
        self.assertEqual(stopped['status'],'search_budget_pending')
        self.assertEqual(stopped['q7'],[])

    def test_correct_exact_endpoint(self):
        start=[0.,0.];end=[.01801,.00001]
        v=connect_air_frontier(start,end,**self.options())
        self.assertEqual(v['status'],'proposed')
        self.assertEqual(v['q7'][0],start)
        self.assertEqual(v['q7'][-1],end)
        self.assertFalse(v['accepted'] or v['dense_verification_complete'])

    def test_interruption(self):
        for fn in (connect_air_frontier,repair_air_chord):
            opts=dict(self.options(),budget_available=lambda:False)
            self.assertEqual(fn([0,0],[.1,0],**opts)['status'],'search_budget_pending')
            with self.assertRaises(ValueError):fn([0,0],[1.1,0],**opts)

    def test_repair_interior_collision(self):
        opts=dict(self.options(),observe=lambda q:dict(valid=abs(q[0])>.01 or q[1]>=.001),
            diagnose=lambda w:[dict(reference_q7=np.zeros(2))])
        result=repair_air_chord([-.1,0.],[.1,0.],**opts)
        self.assertEqual(result['status'],'proposed')
        self.assertEqual(len(result['q7']),3)
        self.assertGreater(result['q7'][1][1],.001)
        self.assertFalse(result['dense_verification_complete'])

    def test_without_contact_model(self):
        for fn in (connect_air_frontier,repair_air_chord):
            v=fn([0.,0.],[.1,0.],**dict(self.options(),observe=lambda q:dict(valid=False)))
            self.assertEqual(v['status'],'contact_model_unavailable')
            self.assertFalse(v['accepted'])
