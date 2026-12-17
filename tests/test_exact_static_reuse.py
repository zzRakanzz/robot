"""An identical cached joint curve needs no new body queries or lost proof files."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,unittest
import glueplan
root=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
sys.path.insert(0,str(root))
import paper_cooperative_runtime as runtime
sys.path.pop(0)

def case():
    operation=dict(task_id='task',robot_id='arm',mode_id='mode',order=0,tool_symbol='outlet',
        process=dict(q7=[[0.,0.],[0.,.1]],time_s=[0.,1.]),
        incoming_air_path=dict(q7=[[0.,0.]],time_s=[0.]),incoming_bridge_id=None)
    source=dict(run_id='source',assignment_id='old_assignment',profile_id='same_physical_profile',
        robot_chains={'arm':[operation]},final_exits=[])
    target=deepcopy(source);target.update(run_id='target',assignment_id='new_assignment')
    receipt=dict(status='complete',execution_component_run_id='source',profile_id=source['profile_id'],
        assignment_id='old_assignment',geometry_queries=87,components=[dict(status='passed',motion_path_id='exact')])
    return source,target,receipt

class ExactStaticReuseTests(unittest.TestCase):
    def test_exact_new_allocation_keeps_static_proof_and_its_relative_dependency(self):
        source,target,receipt=case();snapshot=deepcopy(receipt)
        with TemporaryDirectory()as td:
            folder=Path(td);dependency=folder/'source.json';dependency.write_text('{"evidence":"source"}')
            result=runtime.reuse_exact_static_receipt(source,target,receipt,folder/'new',
                proof_dependencies=[dict(name='proof/source.json',source_path=str(dependency))])
            self.assertEqual((folder/'new/proof/source.json').read_bytes(),dependency.read_bytes())
            self.assertEqual(result['geometry_queries'],0)
            self.assertEqual(result['execution_component_run_id'],'target')
            self.assertEqual(result['assignment_id'],'new_assignment')
            self.assertEqual(result['components'],receipt['components'])
            self.assertEqual(receipt,snapshot)

    def test_changed_pose_timing_tool_or_profile_cannot_reuse_the_receipt(self):
        for change in ('pose','time','tool','profile'):
            source,target,receipt=case();op=target['robot_chains']['arm'][0]
            if change=='pose':op['process']['q7'][-1][-1]+=.1
            elif change=='time':op['process']['time_s'][-1]+=1.
            elif change=='tool':op['tool_symbol']='other_outlet'
            else:target['profile_id']='other_station'
            with TemporaryDirectory()as td,self.assertRaises(ValueError,msg=change):
                runtime.reuse_exact_static_receipt(source,target,receipt,Path(td))

    def test_incomplete_source_is_not_promoted(self):
        source,target,receipt=case();receipt['status']='pending'
        with TemporaryDirectory()as td,self.assertRaises(ValueError):
            runtime.reuse_exact_static_receipt(source,target,receipt,Path(td))

if __name__=='__main__':unittest.main()
