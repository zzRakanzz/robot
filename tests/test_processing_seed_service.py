"""A finite geometry budget must actually reach complete-roster candidates."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from math import comb
import sys,unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

def fixture(count):
    robots=tuple('arm_'+str(i)for i in range(count));chains={};events=[]
    profile_rows={};rails={}
    for i,r in enumerate(robots):
        region='region_'+str(i//2);rail='rail_'+r;bounds=[4.*(i//2),4.*(i//2)+3.2]
        profile_rows[r]=dict(center_world_X_bounds_m=bounds,shared_rail_id=rail,
            rail_region=region,vehicle_side='right'if i%2 else'left')
        rails[rail]=dict(world_X_interval_m=bounds)
        chains[r]=[]
        for order,start in enumerate((1.,2.)):
            task=r+'_task_'+str(order);mode=r+'_mode_'+str(order)
            chains[r].append(dict(task_id=task,mode_id=mode,tool_symbol='test_port',order=order,
                process=dict(time_s=[0.,.001])))
            for code,at,on,phase in [('PATH_SAMPLE',start-.001,False,'approach'),
                ('DISPENSE_START',start,True,'process'),('DISPENSE_END',start+.001,False,'exit')]:
                events.append(dict(robot_id=r,event_code=code,time_s=at,sequence=len(events)+1,
                    seam_id=task,owner_id=mode,tool_symbol='test_port',q7=[0.]*7,glue_on=on,phase=phase))
        events.append(dict(robot_id=r,event_code='EXECUTION_END',time_s=3.,sequence=len(events)+1,
            seam_id=task,owner_id=mode,tool_symbol='test_port',q7=[0.]*7,glue_on=False,phase='hold'))
    profile=SimpleNamespace(robot_ids=robots,profile_id='synthetic_budget',
        to_dict=lambda:dict(robots=profile_rows,rails=rails))
    clock=dict(original_events=events,Cmax_s=3.,command_clock_sha256='synthetic_clock')
    return dict(robot_chains=chains,run_id='synthetic_run'),profile,clock

class Oracle:
    def __init__(self,conflict=False):self.queries=0;self.reused=0;self.conflict=conflict
    def __call__(self,a,sa,b,sb):
        self.queries+=1
        return dict(status='conflict'if self.conflict else'clear',lower_bound_m=0. if self.conflict else .02)

class ProcessingSeedServiceTests(unittest.TestCase):
    def run_seed(self,count,budget,**options):
        components,profile,clock=fixture(count);oracle=options.pop('oracle',Oracle())
        with patch.object(sys,'path',[str(B),*sys.path]):
            import process_overlap_seeds as module
            with patch.object(module,'compose_execution',return_value=dict(common_clock=clock)):
                result=module.find_process_overlap_seeds(components,[],profile,oracle,
                    pair_candidates_per_region=4,retained_pairs_per_region=2,joint_candidates=8,
                    maximum_fresh_queries=budget,wall_seconds=10.,**options)
        return result,oracle

    def test_complete_roster_receives_geometry_before_regions_exhaust_budget(self):
        for count in(3,4,5):
            regional_pairs=sum(comb(min(2,count-start),2)for start in range(0,count,2))
            # Two endpoint samples at coarse and dense resolution per check.
            budget=4*(regional_pairs+comb(count,2))
            result,oracle=self.run_seed(count,budget)
            self.assertEqual(result['joint_candidates_passed'],1)
            self.assertEqual(len(result['selected_processing_overlap_candidates'][0]['tasks']),count)
            self.assertLessEqual(oracle.queries,budget)
            trials=result['trials'];joint=next(i for i,t in enumerate(trials)if t['stage']=='joint_processing_overlap')
            self.assertEqual(joint,(count+1)//2)
            self.assertFalse(result['accepted']);self.assertFalse(result['joint_verified'])
            self.assertFalse(result['full_chain_accepted']);self.assertTrue(result['local_only'])
            self.assertTrue(result['selected_processing_overlap_candidates'][0]['requires_full_chain_verification'])

    def test_conflicting_regions_never_supply_a_complete_roster_seed(self):
        result,_=self.run_seed(4,32,oracle=Oracle(conflict=True))
        self.assertEqual(result['joint_candidates_checked'],0)
        self.assertEqual(result['start_delay_hints_s'],[])
        self.assertFalse(result['accepted'])

    def test_joint_candidates_are_not_repeated_or_extended_past_count_cap(self):
        result,_=self.run_seed(4,1000)
        ids=[t['proposal_id']for t in result['trials']if t['stage']=='joint_processing_overlap']
        self.assertEqual(len(ids),len(set(ids)));self.assertLessEqual(len(ids),8)
        self.assertGreater(len(ids),0)

    def test_clear_regional_groups_do_not_override_cross_region_collision(self):
        class CrossRegionOracle(Oracle):
            def __call__(self,a,sa,b,sb):
                answer=super().__call__(a,sa,b,sb)
                if int(a.split('_')[-1])//2!=int(b.split('_')[-1])//2:
                    answer.update(status='conflict',lower_bound_m=0.)
                return answer
        result,_=self.run_seed(4,1000,oracle=CrossRegionOracle())
        self.assertTrue(all(result['regional_candidates_passed'].values()))
        self.assertGreater(result['joint_candidates_checked'],0)
        self.assertEqual(result['joint_candidates_passed'],0)
        self.assertEqual(result['start_delay_hints_s'],[])
        self.assertTrue(any(r['stage']=='joint_processing_overlap'for r in result['mode_pair_failure_feedback']))
        self.assertFalse(result['full_chain_accepted'])

if __name__=='__main__':unittest.main()
