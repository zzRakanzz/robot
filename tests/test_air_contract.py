"""Actual seven-axis product path structure; synthetic analytical geometry only."""
import unittest
from glueplan import optimize_air_path, shortest_retained_air_path, verification_sample_indices, remap_air_wait_nodes


def q(e):
    return [e, .1, -.2, .3, 0., .2, -.1]


class AirContractTests(unittest.TestCase):
    def test_local_turn_can_be_removed_without_touching_both_ends(self):
        path=dict(q7=[q(x)for x in (0,.1,.9,.3,1.,.2,.4)],
                  time_s=[0.,.1,5.,11.,25.,42.,42.2],tool_symbol='port')
        def run():
            return optimize_air_path(path,duration_for=lambda *args:.5,
                verify_edge=lambda a,b,*args:dict(valid=(a==q(.1) and b==q(.2))),
                proposal_order='counterexample_rail')
        result=run()
        self.assertEqual(result['path']['source_node_indices'],[0,1,5,6])
        self.assertFalse(result['path']['joint_verified'])
        held=optimize_air_path(path,duration_for=lambda *args:.5,protected_indices=[3],
            verify_edge=lambda *args:dict(valid=True),proposal_order='counterexample_rail')
        self.assertIn(3,held['path']['source_node_indices'])

    def test_waits_remain_at_identical_physical_nodes_after_shortcutting(self):
        path=dict(q7=[q(0),q(.8),q(.2),q(.9),q(.4)],time_s=[0.,1.,2.,3.,4.],tool_symbol='port_0')
        result=optimize_air_path(path,protected_indices=[2],duration_for=lambda *args:.1,
            verify_edge=lambda *args:dict(valid=True),proposal_order='counterexample_rail')
        selected=result['path']['source_node_indices']
        mapped=remap_air_wait_nodes({'2':12.5},selected)
        new_index=int(next(iter(mapped)))
        self.assertEqual(result['path']['q7'][new_index],path['q7'][2])
        self.assertEqual(mapped[str(new_index)],12.5)

    def test_removed_wait_anchor_cannot_be_silently_shifted(self):
        with self.assertRaisesRegex(ValueError,'Protect every held air node'):
            remap_air_wait_nodes({'28':129.2},[0,15,40])

    def test_unobserved_edge_is_pending_and_not_a_split_counterexample(self):
        path=dict(q7=[q(0),q(.5),q(.2)],time_s=[0.,1.,2.],tool_symbol='port_0')
        result=optimize_air_path(path,duration_for=lambda a,b,t:.1,
            verify_edge=lambda *args:dict(valid=False,status='budget_pending'),
            proposal_order='counterexample_rail')
        self.assertFalse(result['changed'])
        self.assertEqual(result['counterexample_splits'],[])
        self.assertEqual(len(result['tested_edges']),1)

    def test_counterexample_refinement_preserves_safe_bypass_and_removes_rail_loop(self):
        points=[[0.,0.],[0.,3.],[4.,3.],[4.,2.],[2.,2.],[2.,0.]]
        path=dict(q7=points,time_s=[0.,3.,7.,8.,10.,12.],tool_symbol='rigid_tool')
        def check(a,b,dt,tool):
            for k in range(65):
                x,y=[u+(v-u)*k/64 for u,v in zip(a,b)]
                if .9<=x<=1.1 and -.5<=y<=1.:
                    return dict(valid=False,failed_sample_index=k,required_samples=65)
            return dict(valid=True,source='analytic_planar_obstacle')
        result=optimize_air_path(path,duration_for=lambda a,b,t:max(abs(v-u)for u,v in zip(a,b)),
            verify_edge=check,maximum_new_edges=8,proposal_order='counterexample_rail')
        self.assertTrue(result['counterexample_splits'])
        self.assertLess(result['after']['rail_travel_m'],result['before']['rail_travel_m'])
        self.assertLess(result['after']['duration_s'],result['before']['duration_s'])
        self.assertIn(points[1],result['path']['q7'])
        for a,b in zip(result['path']['q7'],result['path']['q7'][1:]):
            self.assertTrue(check(a,b,0.,'rigid_tool')['valid'])
        self.assertFalse(result['path']['joint_verified'])

    def test_hierarchical_checks_preserve_the_entire_registered_grid(self):
        for count in (1,2,17,31,100,257):
            order=verification_sample_indices(count,priority_fractions=(.91,.5,.91))
            self.assertEqual(sorted(order),list(range(count+1)))
            self.assertEqual(order[0],round(.91*count))

    def test_hierarchical_order_reaches_thin_late_obstacle_before_linear_scan(self):
        # A collision in the last sixteenth of an otherwise clear translation.
        count=256;collides=lambda k:240<=k<=242
        order=verification_sample_indices(count)
        hierarchical=next(i+1 for i,k in enumerate(order)if collides(k))
        linear=next(i+1 for i,k in enumerate(range(count+1))if collides(k))
        self.assertLess(hierarchical,linear//4)
        adapted=verification_sample_indices(count,priority_fractions=(240/count,))
        self.assertTrue(collides(adapted[0]))

    def test_rail_detour_prioritizes_reversal_with_limited_geometry_queries(self):
        path=dict(q7=[q(0),q(.1),q(.2),q(.3),q(.8),q(.3)],
                  time_s=[0.,2.,4.,6.,8.,10.],tool_symbol='port_0')
        queried=[]
        def check(a,b,duration,tool):
            queried.append((a,b))
            return {'valid':True,'source':'analytic_empty_cell'}
        result=optimize_air_path(path,duration_for=lambda a,b,t:max(.01,abs(b[0]-a[0])),
            verify_edge=check,maximum_new_edges=1,proposal_order='rail_detour')
        self.assertEqual(len(queried),1)
        self.assertGreater(result['tested_edges'][0]['projected_rail_saving_m'],.9)
        self.assertLess(result['after']['rail_travel_m'],result['before']['rail_travel_m'])
        self.assertFalse(result['path']['joint_verified'])

    def test_shortcut_callback_gate_and_pending_peer_status(self):
        path = dict(proposal_id="synthetic_path", q7=[q(0),q(.5),q(.2),q(.4)],
                    time_s=[0.,2.,4.,6.],tool_symbol="port_0",glue_on=[False]*4)
        observed = []
        def check(a,b,duration,tool):
            observed.append((a,b,duration,tool))
            return {"valid": all(0 <= p[0] <= .5 for p in (a,b)),
                    "source": "synthetic_rail_box", "body_self_only": True}
        result = optimize_air_path(path, duration_for=lambda a,b,t: max(.01,abs(a[0]-b[0])),
                                   verify_edge=check)
        self.assertTrue(observed)
        self.assertFalse(result["path"]["accepted"])
        self.assertFalse(result["path"]["joint_verified"])
        self.assertEqual(result["path"]["q7"][0],path["q7"][0])
        self.assertEqual(result["path"]["q7"][-1],path["q7"][-1])
        self.assertLess(result["path"]["time_s"][-1],6.)

    def test_protected_transition_and_open_gun_cannot_be_removed(self):
        path = dict(q7=[q(0),q(.2),q(.3),q(.4)],time_s=[0.,1.,2.,3.],tool_symbol="port_0")
        result = optimize_air_path(path,protected_indices=[1],duration_for=lambda a,b,t:.1,
                                   verify_edge=lambda a,b,d,t:{"valid":True})
        self.assertIn(1,result["path"]["source_node_indices"])
        with self.assertRaises(ValueError):
            optimize_air_path(dict(path,glue_on=[False,True,False,False]),
                              duration_for=lambda a,b,t:.1,verify_edge=lambda a,b,d,t:{"valid":True})

    def test_retained_graph_reuses_static_edge_not_peer_acceptance(self):
        records=[{"robot_id":"robot_A","path":{"proposal_id":"source_air","q7":[q(0),q(.2),q(.4)],
                  "time_s":[0.,1.,2.],"tool_symbol":"port_0"},
                  "static_receipt":{"status":"passed","source":"synthetic_analytic"}}]
        result=shortest_retained_air_path(records,q(0),q(.4),robot_id="robot_A",start_tool="port_0",
                                          end_tool="port_0",tool_groups={"port_0":"physical_gun"})
        self.assertEqual(result["status"],"retained_static_path")
        self.assertEqual(result["duration_s"],2.)
        self.assertTrue(result["peer_reverification_required"])
        self.assertFalse(result["accepted"])
        self.assertEqual(len(result["static_edge_sources"]),2)

