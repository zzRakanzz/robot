"""An order move exchanges complete excursions at three identical air nodes."""
from collections import Counter
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import sys,unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from sdk_gate_exchange import circuits,exchange,paths_of,order_candidates,align_pair

def station():
    def path(start,end):
        return dict(q7=[[x]+[0.]*6 for x in (start,0.,end)],time_s=[0.,.4,1.],
                    tool_symbols=['k']*3,glue_on=[False]*3)
    chain={r:[dict(task_id=r+str(i),robot_id=r,order=i+1,incoming_air_path=path(1+2*i,2+2*i),
                   process=dict(q7=[[j]+[0.]*6 for j in (2+2*i,3+2*i)])) for i in range(2)]
           for r in ('front','back')}
    return dict(run_id='new',robot_chains=chain,final_exits=[
        dict(robot_id=r,task_id=r+'1',path=path(5,1))for r in chain])

class GateTests(unittest.TestCase):
    def test_directed_edges_and_endpoints_survive(self):
        c=station();original=deepcopy(c)
        p=list(order_candidates(c,('front','back')))
        self.assertEqual([x['robot_id']for x in p],['front','back'])
        for x in p:
            new=x['components'];r=x['robot_id']
            self.assertFalse(new['accepted'])
            self.assertTrue(new['requires_new_assignment'])
            self.assertEqual(new['robot_chains'][r][0]['task_id'],r+'1')
            def edges(plan):
                return Counter((a[0],b[0],tb-ta)for path in paths_of(plan,r)
                               for a,b,ta,tb in zip(path['q7'],path['q7'][1:],path['time_s'],path['time_s'][1:]))
            self.assertEqual(edges(new),edges(c))
            path=paths_of(new,r)
            self.assertEqual(path[0]['q7'][0],path[-1]['q7'][-1])
            for i,row in enumerate(new['robot_chains'][r]):
                self.assertEqual(row['process']['q7'][0],path[i]['q7'][-1])
                self.assertEqual(row['process']['q7'][-1],path[i+1]['q7'][0])
        self.assertEqual(c,original)

    def test_no_swap_if_nozzle_rail_or_order_disagrees(self):
        c=station()
        p=list(order_candidates(c,('front','back'),precedences=[('front0','front1')]))
        self.assertEqual([x['robot_id']for x in p],['back'])
        cut=circuits(c,'front')[0]
        paths_of(c,'front')[0]['tool_symbols'][1]='other'
        self.assertEqual(circuits(c,'front'),[])
        with self.assertRaises(ValueError):exchange(c,'front',cut)
        paths_of(c,'back')[1]['q7'][1][0]=1e-7
        self.assertEqual(circuits(c,'back'),[])

    def test_exact_offset_breakpoints_on_variable_roster(self):
        for count in (2,3,4,6):
            spans={'p':[(1.,3.)],'q':[(3.,5.)]}
            spans.update({str(i):[(7.,9.)] for i in range(count-2)})
            ends={r:10. for r in spans}
            plans=align_pair(spans,ends,('p','q'),-2.,completion_bound_s=18.,minimum_overlap_s=1.9)
            self.assertTrue(plans)
            self.assertEqual(plans[0]['predicted_all_robot_processing_s'],2.)
            self.assertFalse(plans[0]['accepted'])
            if count>2:self.assertEqual(plans[0]['pair_start_delays_s'],{'p':6.,'q':4.})
            self.assertEqual(align_pair(spans,ends,('p','q'),-2.,completion_bound_s=11.,minimum_overlap_s=1.9),[])

