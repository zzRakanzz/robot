"""Check repair selection without any production route or arm identifiers."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),str(B.parents[1]/'realistic_station_20261104'),*sys.path]):
    from paper_cooperative_runtime import first_outlet_obstruction
    from paper_cold_modes import relative_templates,project_templates
    from generate_remaining_process_modes import retained_entry_choice


class ObstructionTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        folder=self.root/'paper_closed_loop'/'batch'/'cold_modes'/'trial'/'generation'
        folder.mkdir(parents=True)
        self.log=folder/'body_self_observations.jsonl'
        self.provider=dict(attempt_counts={'curve':1},attempted_entry_seeds=[dict(task_id='curve',last_output=str(folder))])
        self.modes=[dict(robot_id='arm',task_id='previous',mode_id='mode-1',tool_symbol='p',whole_process_reachable=True,
                         body_self_verified=True,initial_component_connection_available=True,
                         process={'q7':[[0.2]*7,[0.7]*7]})]

    def query(self,items):
        self.log.write_text(''.join(json.dumps(dict(robot_id='arm',tool_symbol=tool,
            body_scenarios=[dict(pair=[component,'body'],clearance_m=gap)]))+'\n'for tool,component,gap in items))
        return first_outlet_obstruction(self.provider,{'curve'},self.modes,set(),self.root,'gun')

    def test_one_retry_multiple_outlets(self):
        items=[('p','gun',.0004),('s','gun',0)]
        self.assertEqual(self.query(items)['robots'],{'arm':['p','s']})
        self.provider['attempt_counts']['curve']=2
        self.assertIsNone(self.query(items))

    def test_two_obstructed_prefix_passes_do_not_count_as_a_wrist_survey(self):
        self.provider['attempt_counts']['curve']=2
        receipt=self.log.parent.parent/'result.json'
        receipt.write_text(json.dumps(dict(clearance_trials=[])))
        items=[('p','gun',.0004),('s','gun',0.)]
        self.provider['attempted_entry_seeds']*=2
        self.assertIsNone(self.query(items))
        other=self.log.parents[2]/'another'/'generation'
        other.mkdir(parents=True)
        (other.parent/'result.json').write_bytes(receipt.read_bytes())
        self.provider['attempted_entry_seeds'].append(dict(task_id='curve',last_output=str(other)))
        (other/self.log.name).write_bytes(self.log.read_bytes())
        self.assertTrue(self.query(items)['repeated_unsurveyed_contact'])
        seen={('curve',1)}
        result=first_outlet_obstruction(self.provider,{'curve'},self.modes,seen,self.root,'gun')
        self.assertTrue(result['wrist_priority'])
        self.assertIsNone(self.query(items[:1]))
        self.provider['attempt_counts']['curve']=3
        self.assertIsNone(self.query(items))

    def test_distinct_conflicts_required(self):
        self.assertIsNone(self.query([('p','gun',0),('p','gun',.0001),('s','link',0),('s','gun',.001)]))

    def test_reorient_after_link_conflicts_once(self):
        self.provider['attempt_counts']['curve']=2
        receipt=self.log.parent.parent/'result.json'
        trial=dict(task_id='curve',valid=False,body_scenarios=[dict(pair=['elbow','panel'],lower_bound_m=0.)])
        receipt.write_text(json.dumps(dict(clearance_trials=[trial])))
        self.assertTrue(self.query([])['wrist_priority'])
        self.provider['attempt_counts']['curve']=3
        self.assertIsNone(self.query([]))

    def test_retain_measured_prefix_instead_of_repeating_tool_search(self):
        self.provider.update(attempt_counts={'curve':2},profile_id='same')
        receipt=self.log.parent.parent/'result.json'
        receipt.write_text(json.dumps(dict(clearance_trials=[dict(task_id='curve',valid=True)])))
        partial=dict(geometry_checked_nodes_only=True,source_u=[.1,1.],q7=[[0]*7,[.2]*7])
        attempt=dict(status='search_pending',failure=dict(reason='search_budget_pending',partial_point_follow=partial),
                     relative_seed=dict(reoriented_after_contact=True))
        record=dict(task_id='curve',attempts=[attempt])
        (self.log.parent/'process_modes.json').write_text(json.dumps(dict(profile_id='same',records=[record])))
        self.assertTrue(self.query([])['continue_only'])
        self.provider['attempt_counts']['curve']=3
        self.assertTrue(self.query([])['continue_only'])
        self.provider['attempt_counts']['curve']=4
        self.assertIsNone(self.query([]))
        self.provider['attempt_counts']['curve']=2
        self.provider['profile_id']='changed'
        self.assertIsNone(self.query([]))

    def test_recover_rotated_choice_across_anchor_renumbering(self):
        attempt=dict(robot_id='left',seed_q7=[.2]*7,entry_anchor_tool_symbol='p',
                     rail_controls_m=[.3]*4,axial_roll_rad=0.,world_tilt_rotvec_rad=[0.]*3,
                     tool_symbol='s',continuous_branch_rank=1,entry_source_u=1.,
                     entry_direction_field='entry_constant_tool_pose',
                     entry_world_rotation_offset_rad=[.3,-.7,.4])
        anchor=dict(robot_id='left',tool_symbol='p',q7=[.2]*7,anchor_id='new')
        others=[dict(anchor,robot_id='right'),dict(anchor,tool_symbol='s'),dict(anchor,q7=[.3]*7)]
        choice,entry=retained_entry_choice(attempt,others+[anchor],(0.,.4),self.fail)
        self.assertIs(entry[0],anchor)
        self.assertEqual(entry[3],[.3,-.7,.4])
        self.assertEqual(choice[3],'s')
        self.assertEqual(choice[4].tolist(),[.2]*7)
        self.assertIsNone(retained_entry_choice(attempt,others,(0.,.4),lambda:None))
        self.assertIsNone(retained_entry_choice(attempt,[anchor],(0.,.29),self.fail))

    def test_connected_receiver_uses_nearby_projection_only_after_retry(self):
        import paper_cold_modes as pcm
        robot=dict(world_from_base_zero_m=np.eye(4),e1_world_displacement_per_m=[1.,0.,0.],
                   fixed_rail_interval_m=[0.,.8],initial_q7=[0.]*7)
        arm=SimpleNamespace(axes=np.eye(6,3),pivots=np.zeros((6,3)),limits_rad=np.tile([-1.,1.],(6,1)),
            tool=lambda q:np.eye(4),process_point=lambda q:(np.array([q[0],0.,0.]),None))
        donor=dict(self.modes[0],robot_id='other',mode_id='donor')
        args=([*self.modes,donor],[dict(robot_id='arm')],{'arm':robot,'other':robot},lambda *a:arm,0.)
        self.assertFalse(relative_templates(*args))
        templates=relative_templates(*args,local_retry=True)
        geometry=SimpleNamespace(ensure_body=lambda:None,full_geometry=SimpleNamespace(parts=[None]),
            arm=lambda *a:arm,check_static=lambda *a:dict(valid=True,body_scenarios=[]))
        with patch.object(pcm,'surface_points'),patch.object(pcm,'path_obstacles'), \
             patch.object(pcm,'clearance_directions',return_value=(0.,[])), \
             patch.object(pcm,'recover_tool_pose',side_effect=lambda a,q,*args,**kw:(q,0.,0.)):
            for distance,limit,expected in [(.05,2,0),(.4,1,1),(.4,2,2)]:
                hints={'arm':{}}
                log=pcm.guide_tool(geometry,[[.3,.05,0.],[.4,.05,0.]],'new',templates,hints,
                    ['p'],limit,float('inf'),local_distances={'arm':distance})
                self.assertEqual(len(log),expected)
                if expected:
                    seed=hints['arm']['p']
                    self.assertEqual(seed['source_mode_id'],'donor')
                    self.assertFalse(seed['geometry_inherited'])
                    self.assertEqual(seed['both_endpoints_checked'],expected==2)

    def test_project_within_receiver_rail_and_no_clearance_inheritance(self):
        robot=dict(world_from_base_zero_m=np.eye(4),e1_world_displacement_per_m=[-1.,0.,0.],
                   fixed_rail_interval_m=[0.,.8])
        def arm_for(*args):return SimpleNamespace(process_point=lambda q:(np.array([-q[0],0.,0.]),None))
        args=(self.modes,[dict(robot_id='arm')],{'arm':robot},arm_for,0.)
        self.assertFalse(relative_templates(*args))
        tpl=relative_templates(*args,reorient={'arm'})['arm']
        hint=project_templates(tpl,[[-1.,0.,0.],[-1.2,0.,0.]],'new')['p']
        self.assertEqual(hint['q7'][0],.8)
        self.assertFalse(hint['geometry_inherited'])
        self.assertFalse(project_templates(tpl,[[0.,0.,0.]],'previous'))
