"""A new execution choice must not erase earlier optimized air corridors."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import json,tempfile
import glueplan

sys.path.insert(0,str(Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'))
from current_verified_playback import CurrentVerifiedPlayback
from coupled_task_allocation import expand_retained_transfer_graph
import sdk_timing_seed
sys.path.pop(0)


def event(t,q,*,on=False,tool='gun'):
    return dict(robot_id='arm',time_s=t,q7=q,tool_symbol=tool,
                glue_on=on,phase='process'if on else'air')


def batch(identity,events):
    return dict(batch_id=identity,clock=dict(clock_sha256=identity,original_events=events))


class QualifiedAirReuseTests(unittest.TestCase):
    def store(self,batches):
        store=CurrentVerifiedPlayback.__new__(CurrentVerifiedPlayback)
        store.profile=SimpleNamespace(robot_ids=['arm'])
        store.publication_paths=lambda:iter(batches)
        store.load=lambda *,path:batches[path]
        return store

    def test_runtime_shortcut_remains_available_when_an_execution_mode_is_added(self):
        initial=[0.,0.];target=[.5,.5]
        publications={'package':batch('old',[event(0,initial),event(8,[1.,1.]),event(16,target)]),
                      'optimized':batch('new',[event(0,initial),event(2,target)])}
        store=self.store(publications)
        modes=[dict(robot_id='arm',tool_symbol='gun',task_id='curve',mode_id='mode',
                    process=dict(q7=[target,target],time_s=[0.,1.]))]
        edges=expand_retained_transfer_graph(modes,[],transit_modes=modes,
            auxiliary_air_paths=store.air_paths(),rail_bounds_by_robot={'arm':[-2.,2.]},
            initial_states={'arm':dict(q7=initial,tool_symbol='gun')})
        entry=next(e for e in edges if e['source_task_id']=='@initial')
        self.assertEqual(entry['time_s'][-1],2.)
        self.assertEqual(entry['q7'],[initial,target])
        self.assertFalse(entry['joint_verified'])

    def test_unqualified_publications_and_duplicate_clocks_are_not_added(self):
        value=batch('clock',[event(0,[0.,0.]),event(1,[.2,.3])])
        store=self.store({'package':value,'duplicate':value,'changed_scene':None})
        paths=store.air_paths()
        self.assertEqual(len(paths),1)
        self.assertEqual(paths[0]['source']['source_clock_sha256'],'clock')
        self.assertFalse(paths[0]['joint_verified'])

    def test_process_motion_and_tool_switch_never_become_unchecked_air_chords(self):
        events=[event(0,[0.,0.]),event(1,[.1,.1]),event(2,[.2,.2],on=True),
                event(3,[.3,.3]),event(4,[.4,.4],tool='other'),event(5,[.5,.5],tool='other')]
        paths=self.store({'current':batch('clock',events)}).air_paths()
        self.assertEqual([p['q7']for p in paths],[[[0.,0.],[.1,.1]],[[.4,.4],[.5,.5]]])
        self.assertTrue(all(not any(p['glue_on'])for p in paths))
        self.assertEqual(len({p['air_path_id']for p in paths}),2)

    def test_only_qualified_current_runtime_sources_enter_geometry_reuse(self):
        root=Path('work/results')
        valid=root/'paper_closed_loop'/('a'*32)/'publication.json'
        invalid=root/'paper_closed_loop'/('b'*32)/'publication.json'
        package=Path('station/package/publication.json')
        store=self.store({valid:{},invalid:None,package:{}})
        store.station=SimpleNamespace(results_dir=root)
        self.assertEqual(store.qualified_current_run_ids(),['a'*32])

    def test_explicit_start_and_internal_waits_are_not_air_motion_cost(self):
        nodes=[event(0,[0.,0.]),event(0,[0.,0.]),event(10,[0.,0.]),
            event(11,[.1,.1]),event(11,[.1,.1]),event(16,[.1,.1]),event(17,[.2,.2])]
        for i,code,owner in [(1,'WAIT_START','initial'),(2,'WAIT_END','initial'),
                              (4,'WAIT_START','internal'),(5,'WAIT_END','internal')]:
            nodes[i].update(event_code=code,owner_id=owner)
        paths=self.store({'current':batch('clock',nodes)}).air_paths()
        self.assertEqual(paths[0]['time_s'],[0.,1.,2.])
        self.assertEqual(paths[0]['q7'],[[0.,0.],[.1,.1],[.2,.2]])
        self.assertEqual(paths[0]['source']['last_source_time_s'],17.)

    def test_unmarked_motion_duration_is_preserved(self):
        paths=self.store({'current':batch('clock',[event(0,[0.,0.]),
            event(5,[0.,0.]),event(6,[.1,.1])])}).air_paths()
        self.assertEqual(paths[0]['time_s'],[0.,5.,6.])

    def test_history_only_projects_matching_task_set_and_current_publication(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);publications={}
            profile=dict(robots={'arm':dict(initial_q7=[0.,0.])})
            nodes=[dict(event(0,[0.,0.]),event_code='DISPENSE_START',seam_id='task')]
            for name,cost,tasks,stale in [('slow',20,['task'],False),
                ('fast',10,['task'],False),('wrong_tasks',5,['other'],False),
                ('changed',1,['task'],True)]:
                p=root/'paper_closed_loop'/name/'publication.json';p.parent.mkdir(parents=True)
                clock=dict(clock_sha256=name,Cmax_s=cost,original_events=nodes)
                publications[p]=dict(clock=clock,summary=dict(task_ids=tasks))
                execution=dict(common_clock=dict(clock,Cmax_s=999)if stale else clock,
                    native_request=dict(shared_profile=profile),start_delays_s={'arm':float(cost)})
                p.with_name('selected_execution.json').write_text(json.dumps(execution),encoding='utf-8')
            store=self.store(publications);store.station=SimpleNamespace(results_dir=root)
            target=dict(common_clock=dict(original_events=nodes),native_request=dict(shared_profile=profile))
            hints=store.timing_hints(target)
            self.assertEqual(hints['start_delay_hints_s'],[{'arm':10.},{'arm':20.}])
            self.assertTrue(all(not h['accepted']and not h['joint_verified']
                and h['requires_new_all_pair_check']for h in hints['start_delay_hint_sources']))


if __name__=='__main__':unittest.main()
