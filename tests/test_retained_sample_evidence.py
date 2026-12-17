import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'

class AirEvidence(unittest.TestCase):
    def setUp(self):
        path=patch.object(sys,'path',[str(B),*sys.path])
        path.start();self.addCleanup(path.stop)
        import paper_cooperative_runtime as rt
        from paper_closed_loop_shared import digest
        self.rt=rt
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.frames={'alpha':dict(world_from_base_zero_m=[0.,1.,0.],e1_world_displacement_per_m=[1.,0.,0.])}
        self.profile=dict(profile_id='rails',robots=self.frames)
        self.station=SimpleNamespace(results_dir=self.root,tool_variants={
            'port':dict(zero_tool_to_robot_matrix=[1]),'other':dict(zero_tool_to_robot_matrix=[2])},
            paper_physical_components={'body':'part1'},
            scenario=SimpleNamespace(profile=SimpleNamespace(to_dict=lambda:self.profile)))
        self.observations=self.root/'samples.jsonl'
        path=dict(air_path_id='passage',body_self_verified=True,robot_id='alpha',tool_symbol='port',
            static_component=dict(current_required_sampling_complete=True,body_shifts_m=[0.,-.001,.001],
            thresholds_m=dict(body=.001,self=.001),observation_file=str(self.observations)))
        folder=self.root/'paper_mode_feedback';folder.mkdir()
        (folder/'provider.json').write_text(json.dumps(dict(profile_id='rails',base_frames=self.frames,
            physical_components={'body':'part1'},source_task_references={},paths=[path])))
        ctx=digest(dict(physical={'body':'part1'},frames=self.frames))
        self.q=[[x,0.,0.,0.,0.,0.,0.]for x in (0.,.003,.006)]
        self.rows=[dict(robot_id='alpha',tool_symbol='port',physical_scene=ctx,valid=True,
            observation_id=i,q7=q,self_clearance_m=.002,body_scenarios=[
            dict(shift_m=y,clearance_m=.0012,status='separated')for y in (0.,-.001,.001)])
            for i,q in enumerate(self.q)]
        self.air=dict(q7=self.q[::2],time_s=[0.,.05],glue_on=[False,False],tool_symbol='port',
            source_slices=[dict(kind='retained_air_corridor',path_id='passage')])
        self.comp=dict(robot_chains={},final_exits=[dict(path=self.air,task_id='last',robot_id='alpha')],
            run_id='check',assignment_id='choice',profile_id='rails')
        self.count=0

    def run_check(self,expected,valid=True):
        self.observations.write_text(''.join(json.dumps(row)+'\n'for row in self.rows))
        def observe(r,t,q):
            return dict(robot_id=r,tool_symbol=t,q7=q,valid=valid)
        self.count+=1
        directory=self.root/str(self.count)
        directory.mkdir()
        with patch.object(self.rt,'input_backend',return_value=self.root),patch.object(self.rt,'static_edge',return_value=None):
            proof=self.rt.check_selected_static(self.station,self.comp,SimpleNamespace(check_static=observe),
                directory,lambda _:None)
        self.assertEqual(proof['geometry_queries'],expected)
        self.assertEqual(proof['status'],'complete' if valid else 'pending')
        return proof

    def test_reverse_order_and_denser_grid(self):
        self.air['q7'].reverse()
        result=self.run_check(0)
        self.assertEqual(result['reused_static_subdivision_count'],3)
        self.assertFalse(result['components'][0]['edge_references'][0]['receipt']['joint_verified'])
        self.air['time_s'][-1]=.10
        self.run_check(2)

    def test_station_rail_and_mount(self):
        self.station.paper_physical_components['body']='part2'
        self.run_check(3)
        self.station.paper_physical_components['body']='part1'
        self.profile['profile_id']='shorter rail'
        self.run_check(3)
        self.profile['profile_id']='rails'
        self.air['tool_symbol']='other'
        self.run_check(3)
        self.air['tool_symbol']='port'
        self.frames['alpha']['world_from_base_zero_m'][0]=.001
        self.run_check(3)

    def test_required_shift_and_rejection(self):
        self.rows[1]['body_scenarios'].pop()
        self.run_check(1,False)
        self.rows[0]['self_clearance_m']=.0009
        self.run_check(2)
        self.rows[2]['physical_scene']='other'
        self.run_check(3)

    def test_no_rounding_or_hidden_gun(self):
        self.air['q7']=[list(q)for q in self.air['q7']]
        self.air['q7'][0][0]=1e-9
        self.run_check(2)
        self.air['glue_on'][1]=True
        self.run_check(3)

    def test_negative_observation_cannot_be_outvoted(self):
        self.rows.insert(0,dict(self.rows[-1],valid=False))
        self.run_check(1,False)

