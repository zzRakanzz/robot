"""Arm substitution is a fresh motion, even when its static samples can be reused."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import glueplan

BACKEND = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(BACKEND), *sys.path]):
    from sdk_arm_transfer import insertions, probe
    from sdk_exchange_assignment import _motions
    from sdk_transfer_static import transfer_receipt
    from shared_route_common_time import fingerprint, motion_path_id


def path(*indices):
    return dict(q7=[[0., i*.001, 0., 0., 0., 0., 0.] for i in indices],
                time_s=[.02*i for i in range(len(indices))], tool_symbol='port',
                glue_on=[False]*len(indices))


def process(first, last):
    p = path(first, last)
    return dict(q7=p['q7'], time_s=p['time_s'], source_u=[0., 1.])


def operation(owner, task, start, end, air):
    return dict(robot_id=owner, mode_id=task, task_id=task, tool_symbol='port',
                process=process(start, end), incoming_air_path=air)


class TransferStaticTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / 'observations.jsonl'
        variants = dict(port={}, inclined={}, different=dict(mesh='other'))
        physical = dict(cad_models={'tool_mount.json': dict(mesh='mounted',variants=variants,
                        zero_tool_to_robot_matrix=[[1., 0.], [0., 1.]])})
        frames = {r: dict(world_from_base_zero_m=[[1.]], e1_world_displacement_per_m=[1.,0.,0.])
                  for r in ('left','right')}
        profile = SimpleNamespace(to_dict=lambda:dict(profile_id='p',robots=frames))
        seam = dict(nodes=[0,1], explicit_spray_axis=None)
        self.station = SimpleNamespace(scenario=SimpleNamespace(profile=profile), seams={'a':seam},
                                      tool_variants=variants, paper_physical_components=physical)
        scene = fingerprint(dict(physical=physical, frames=frames))
        shifts = [0., -.001, .001]
        self.records = [dict(robot_id='right', tool_symbol='port', q7=path(i)['q7'][0],
                             valid=True, physical_scene=scene, observation_id=i, self_clearance_m=.002,
                             body_scenarios=[dict(shift_m=s, clearance_m=.002) for s in shifts])
                        for i in (0,7,8,5)]
        self.save_points()
        def proof(a,b):
            return dict(time_invariant_body_self_available=True, current_required_sampling_complete=True,
                        observation_ids=[a,b], observation_file=str(self.file), physical_scene=scene,
                        body_shifts_m=shifts, thresholds_m=dict(body=.001,self=.001),
                        minimum_body_m=.002, minimum_self_m=.002)
        self.parent = dict(profile_id='p', assignment_id='first', run_id='original', scenario_id='station',
            robot_chains=dict(left=[operation('left','a',1,2,path(0,1)),operation('left','b',3,4,path(2,0,3))],
                              right=[operation('right','c',5,6,path(0,5))]),
            final_exits=[dict(robot_id='left',task_id='b',path=path(4,0)),
                         dict(robot_id='right',task_id='c',path=path(6,0))])
        self.receipt = dict(schema='selected_execution_static_receipt/v1',status='complete',profile_id='p',
            assignment_id='first', execution_component_run_id='original',selected_bridge_path_ids=[],
            physical_components_sha256=fingerprint(physical),components=[
                dict(robot_id=r,kind=k,task_id=t,motion_path_id=motion_path_id(r,p),status='passed')
                for r,k,t,p in _motions(self.parent)])
        move = process(7,8)
        mid = 'mode:'+fingerprint(dict(task='a',robot='right',profile='p',process=move))[:32]
        self.mode = dict(robot_id='right',task_id='a',mode_id=mid,tool_symbol='port',process=move,
                         target_profile_id='p',new_numeric_process_pass=True,source_task_reference=seam,
                         body_self_verified=True,whole_process_reachable=True,static_component=proof(7,8))
        self.extra = [dict(path(a,b),robot_id='right',profile_id='p',body_self_verified=True,
                           current_numeric_pass=True,static_component=proof(a,b)) for a,b in ((0,7),(8,5))]
        groups = dict(port='mount')
        choice, = insertions(self.parent,{},self.mode,self.extra,physical_groups=groups)
        alt = probe(self.parent,self.mode,self.extra,groups,choice)
        self.child = dict(alt,assignment_id='second',profile_id='p',scenario_id='station')

    def save_points(self):
        self.file.write_text(''.join(json.dumps(r)+'\n' for r in self.records),encoding='utf8')

    def transfer(self):
        return transfer_receipt(self.station,self.parent,self.child,self.receipt,self.mode,self.extra)

    def test_reuses_only_directed_edges_and_observed_mode(self):
        before = fingerprint([self.parent,self.receipt])
        self.child['robot_chains']['right'][0]['incoming_air_path']['tool_symbols'][0] = 'inclined'
        receipt = self.transfer()
        self.assertEqual(receipt['reuse'], dict(parent=3, new_graph=2))
        self.assertEqual(receipt['assignment_id'], 'second')
        self.assertEqual(receipt['execution_component_run_id'], self.child['run_id'])
        self.assertEqual(receipt['geometry_queries'], 0)
        self.assertFalse(receipt['moving_peer_evidence_inherited'])
        self.assertEqual([row['motion_path_id'] for row in receipt['components']],
                         [motion_path_id(r,p) for r,k,t,p in _motions(self.child)])
        self.assertEqual(fingerprint([self.parent,self.receipt]), before)

    def test_directed_edge_and_sampling(self):
        path = self.child['robot_chains']['right'][0]['incoming_air_path']
        path['time_s'][-1] = .026
        self.assertIsNone(self.transfer())
        path['time_s'][-1] = .02
        path['q7'].reverse()
        self.assertIsNone(self.transfer())

    def test_scene_and_source_receipt(self):
        self.receipt['components'][0]['status'] = 'pending'
        self.assertIsNone(self.transfer())
        self.receipt['components'][0]['status'] = 'passed'
        self.receipt['physical_components_sha256'] = 'wrong'
        self.assertIsNone(self.transfer())

    def test_pre_exchange_receipt_needs_allocation_geometry(self):
        self.receipt.pop('physical_components_sha256')
        self.assertIsNone(self.transfer())
        self.parent['physical_components'] = self.station.paper_physical_components
        self.assertIsNotNone(self.transfer())
        self.child['final_exits'].pop()
        self.assertIsNone(self.transfer())

    def test_missing_interior_sample(self):
        self.extra[0]['time_s'][-1] = .04
        self.child['robot_chains']['right'][0]['incoming_air_path']['time_s'][-1] = .04
        self.assertIsNone(self.transfer())
        self.records.append(dict(self.records[0], q7=path(3.5)['q7'][0], observation_id=100))
        self.extra[0]['static_component']['observation_ids'].append(100)
        self.save_points()
        self.assertIsNotNone(self.transfer())

    def test_stale_reference_and_pose(self):
        self.station.seams['a'] = dict(nodes=[0,2])
        self.assertIsNone(self.transfer())
        self.station.seams['a'] = self.mode['source_task_reference']
        self.records[1]['q7'][0] = .01
        self.save_points()
        self.assertIsNone(self.transfer())
        self.file.unlink()
        self.assertIsNone(self.transfer())

    def test_no_blanket_inheritance(self):
        self.extra[0]['static_component']['body_shifts_m'] = [0.]
        self.assertIsNone(self.transfer())
        self.extra[0]['static_component']['body_shifts_m'] = [0.,-.001,.001]
        self.extra[0]['body_self_verified'] = False
        self.assertIsNone(self.transfer())
        self.extra[0]['body_self_verified'] = True
        self.extra[0]['robot_id'] = 'left'
        self.assertIsNone(self.transfer())

    def test_mount_and_gun_state(self):
        path = self.child['robot_chains']['right'][0]['incoming_air_path']
        path['tool_symbols'][1] = 'different'
        self.assertIsNone(self.transfer())
        path['tool_symbols'][1] = 'port'
        path['glue_on'][0] = True
        self.assertIsNone(self.transfer())

    def test_only_one_process_may_change(self):
        self.child['robot_chains']['left'][0] = dict(self.child['robot_chains']['left'][0],
                                                     process=process(5,6))
        self.assertIsNone(self.transfer())
