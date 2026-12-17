"""Preserve validated point work across arm and entry changes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys,json
import glueplan

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from paper_cold_modes import task_resume_outputs,V1_POLICY,needs_bridge_reserve


class PointResumeSelection(TestCase):
    def test_donor_arm_does_not_reserve_other_arms_generation_budget(self):
        qualified={('alpha','port',())}
        self.assertTrue(needs_bridge_reserve(qualified,None))
        self.assertTrue(needs_bridge_reserve(qualified,{'alpha'}))
        self.assertFalse(needs_bridge_reserve(qualified,{'beta'}))
        self.assertFalse(needs_bridge_reserve(set(),None))

    def select(self,*,full_other=False,valid=True,same=True,targets=None):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=root/'previous/cold_modes/trace/generation'
            p.mkdir(parents=True)
            ref=dict(curves={'bead':dict(reference_revision='rev')},current_task_references={'bead':'hash'})
            (p.parent/'reference_curves.json').write_text(json.dumps(ref))
            provider=dict(source_task_references=ref['current_task_references'],
                attempted_entry_seeds=[dict(task_id='bead',last_output=str(p))])
            rows=[]
            def attempt(robot,port,end,check=True,attached=True):
                q=[[n]*7 for n in range(4)]
                for i,x in enumerate(q):
                    rows.append(dict(robot_id=robot,tool_symbol=port,q7=x,
                        physical_scene='car',valid=check or i!=2))
                entry=dict(policy=V1_POLICY,profile_id='profile',physical_scene='car',reference_revision='rev',
                    robot_id=robot,tool_symbol=port,complete=True,anchor_q7=q[0],entry_source_u=0.,
                    q7=q[:2],fraction=[0.,1.],edges=[{}])
                partial=dict(geometry_checked_nodes_only=True,source_u=[0.,end],q7=[q[1]if attached else q[3],q[2]])
                return dict(robot_id=robot,tool_symbol=port,entry_anchor_tool_symbol=port,seed_q7=q[0],
                    entry_continuation=entry,status='search_pending',failure=dict(partial_point_follow=partial))
            attempts=[attempt('A','wide',.9,valid,same),attempt('A','short',.3),
                      attempt('B','other',1. if full_other else .2)]
            (p/'process_modes.json').write_text(json.dumps(dict(profile_id='profile',
                records=[dict(task_id='bead',attempts=attempts)])))
            (p/'body_self_observations.jsonl').write_text('\n'.join(map(json.dumps,rows)))
            saved=task_resume_outputs(provider,['bead'],ref,dict(profile_id='profile'),'car',
                root/'new/cold_modes/next',target_robots=targets)
            return saved['pending_entry_anchors'][0]

    def test_target_filtered_before_selecting_best_anchor(self):
        self.assertEqual(self.select(full_other=True)['robot_id'],'B')
        a=self.select(full_other=True,targets={'bead':{'A'}})
        self.assertEqual(a['selected_tool_symbol'],'wide')
        self.assertEqual(a['entry_stage_progress'][:2],[4.5,.9])
        self.assertFalse(a['current_static_or_joint_acceptance_inherited'])

    def test_missing_or_unattached_trace_cannot_displace_observed_prefix(self):
        for args in (dict(valid=False),dict(same=False)):
            self.assertEqual(self.select(**args)['selected_tool_symbol'],'short')

