"""Give mode generation physically reachable starts near disconnected source curves."""
from pathlib import Path
from dataclasses import replace
import argparse,json,sys

PAPER=Path(__file__).resolve().parents[1];ROOT=PAPER.parents[2]
BACKEND=ROOT/'outputs/共轨已验批次回放候选_20261126/desktop/package-resources/workspace/abb_planner_release/backend'
read=lambda p:json.loads(Path(p).read_text('utf-8'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--packet',type=Path,required=True)
    ap.add_argument('--mode-menu',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--outside-request-components',action='store_true')
    ap.add_argument('--all-disconnected',action='store_true')
    args=ap.parse_args();packet=read(args.packet)
    profile=read(PAPER/'results/independent_rail_station_profile_current/profile.json')
    workspace=Path(read(BACKEND.parents[2]/'runtime_asset_references.json')['workspace_root'])
    source_curves=read(PAPER/'data/reference_curves.json')['curves']
    result=build_initial_corridor_seeds(packet,read(args.mode_menu),profile,workspace,source_curves,
        all_disconnected=args.all_disconnected,outside_request_components=args.outside_request_components,
        source_packet=str(args.packet.resolve()))
    args.output.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),'utf-8')
    print(json.dumps(dict(tasks=len(result['tasks']),anchors=len(result['anchors']),
        output=str(args.output),geometry_queries=0),ensure_ascii=False))


def build_initial_corridor_seeds(packet,modes,profile,workspace,source_curves,*,
        all_disconnected=False,outside_request_components=False,source_packet=None,
        attempted_entry_seeds=(),generation_tasks=(),initial_anchor_states=None,pending_entry_anchors=()):
    """Use the exact same retained-node projection for research and desktop."""
    menu={m['mode_id']:m for m in modes}
    sys.path.insert(0,str(workspace/'realistic_station_20261104'))
    sys.path.insert(0,str(Path(__file__).parent))
    import kinematics
    import numpy as np
    from retained_air_graph import RetainedAirGraph
    from reference_curves import ReferenceCurve
    from cross_side_constraint import evaluate_owner,resolve_policy
    policy=resolve_policy(packet.get('ownership_policy'))
    graph=RetainedAirGraph(packet['experience_edges']);graph.configure_tasks(packet['task_modes'],packet['initial_states'])
    selected={m['task_id']:menu[m['mode_id']]for m in packet['task_modes']}
    targets={}
    for request in packet['requests']:
        for q in (request['source_q7'],request['target_q7']):
            component=graph.component(request['robot_id'],q)
            if not component['contains_initial']:
                for task in component['task_ids']:targets[task]=selected[task]
    if all_disconnected:
        targets={task:mode for task,mode in selected.items()
            if not graph.component(mode['robot_id'],mode['process']['q7'][0])['contains_initial']}
    elif outside_request_components:
        excluded=set(targets)
        targets={task:mode for task,mode in selected.items()if task not in excluded
            and not graph.component(mode['robot_id'],mode['process']['q7'][0])['contains_initial']}
    for task in generation_tasks:
        targets.setdefault(task['task_id'],task)
    mounts=read(workspace/'realistic_station_20261104/cad/tool_mount.json')
    arms={};initial_nodes={};pose_cache={};anchors={};tasks=[]
    tried={(a['task_id'],a['robot_id'],a['tool_symbol'],tuple(round(float(q),10)for q in a['q7']))
        for a in attempted_entry_seeds if a.get('last_reason')not in
        {'search_budget_pending','air_connection_budget_pending'}}
    def outlet_entries(task,rid,tool):
        identity=rid,tool
        if identity not in arms:
            p=profile['robots'][rid]
            arms[identity]=replace(kinematics.load_arm(rid,tool),
                base_zero=np.asarray(p['world_from_base_zero_m']),
                rail_sign=float(p['e1_world_displacement_per_m'][0]),rail_bounds=tuple(p['rail_bounds_e1_m']))
        arm=arms[identity]
        if rid not in initial_nodes:
            initial_nodes[rid]=[q for q in graph.graphs.get(rid,{})if graph.component(rid,q)['contains_initial']]
        states=list(initial_nodes[rid])
        initial=(initial_anchor_states or{}).get(rid)
        physical_mount=np.asarray({**mounts,**mounts['variants'][tool]}['zero_tool_to_robot_matrix'])
        if (initial and initial['observation']['valid'] and
            np.array_equal(np.asarray(initial['physical_tool_mount']),physical_mount)):
            q0=tuple(initial['q7'])
            if q0 not in states:states.append(q0)
        if not states:return []
        if identity not in pose_cache:
            pose_cache[identity]=[arm.process_point(q)for q in states]
        positions=np.asarray([p[0]for p in pose_cache[identity]])
        reference=ReferenceCurve.from_dict(source_curves[task])
        source=np.asarray(reference.source_points_m);progress=np.asarray(reference.source_progress)
        if len(source)>1:
            edges=np.diff(source,axis=0);squared=np.sum(edges*edges,axis=1)
            fractions=np.clip(np.sum((positions[:,None,:]-source[None,:-1,:])*edges[None,:,:],axis=2)
                /np.maximum(squared[None,:],1e-30),0.,1.)
            projections=source[None,:-1,:]+fractions[:,:,None]*edges[None,:,:]
            distances=np.linalg.norm(positions[:,None,:]-projections,axis=2)
            segments=np.argmin(distances,axis=1);rows=np.arange(len(states))
            nearest=distances[rows,segments]
            nearest_progress=progress[segments]+fractions[rows,segments]*np.diff(progress)[segments]
            nearest_points=projections[rows,segments]
        else:
            nearest=np.linalg.norm(positions-source[0],axis=1)
            nearest_progress=np.zeros(len(states));nearest_points=np.repeat(source[:1],len(states),axis=0)
        choices=[]
        def was_tried(index):
            return (task,rid,tool,tuple(round(float(v),10)for v in states[int(index)]))in tried
        pending=next((row for row in pending_entry_anchors if row['task_id']==task and row['robot_id']==rid
            and row['tool_symbol']==tool),None)
        pending_index=(next((i for i,q in enumerate(states)if list(q)==pending['q7']),None)if pending else None)
        def make_entry(index):
            q=np.asarray(states[int(index)]);point=positions[int(index)]
            source_u=float(nearest_progress[index])
            key=rid,tool,tuple(q)
            if key not in anchors:
                aid=f'initial_corridor_{len(anchors):04d}_{rid}'
                request=dict(bridge_id=aid,robot_id=rid,source_task_id='@initial',target_task_id='@mode_seed',
                    source_q7=profile['robots'][rid]['initial_q7'],target_q7=q.tolist(),
                    source_tool_symbol=profile['robots'][rid]['source_initial_tool_symbol'],target_tool_symbol=tool)
                path=graph.connect(request)
                anchors[key]=dict(anchor_id=aid,robot_id=rid,tool_symbol=tool,q7=q.tolist(),
                    virtual_tcp_world_m=point.tolist(),physical_outlet_world_m=pose_cache[identity][int(index)][2].tolist(),
                    tool_rotation_world=arm.tool(q)[:3,:3].tolist(),initial_air_path=path,
                    complete_initial_component_path_available=True,current_static_sampling_complete=False,
                    joint_verified=False,glue_on=False)
            anchor=anchors[key]
            return dict(anchor_id=anchor['anchor_id'],robot_id=rid,tool_symbol=tool,q7=q.tolist(),virtual_tcp_world_m=point.tolist(),
                nearest_source_u=float(source_u),distance_to_reference_m=float(nearest[index]),
                projected_source_xyz_m=nearest_points[index].tolist(),
                previously_attempted_entry=was_tried(index),
                nearest_source_method='exact_original_polyline_segment_projection',
                initial_air_duration_s=anchor['initial_air_path']['time_s'][-1])
        # Preserve one admitted pending anchor already in this initial component;
        # fill the other two slots by the unchanged proximity/diversity rule.
        for index in sorted(range(len(states)),key=lambda index:(was_tried(index),nearest[index])):
            if index==pending_index:continue
            q=np.asarray(states[int(index)]);point=positions[int(index)]
            if any(np.max(np.abs(q-np.asarray(c['q7']))/np.array([.10,.15,.15,.15,.30,.30,.30]))<1.
                and np.linalg.norm(point-np.asarray(c['virtual_tcp_world_m']))<.08 for c in choices):continue
            choices.append(make_entry(index))
            if len(choices)>=(2 if pending_index is not None else 3):break
        if pending_index is not None:
            retained=make_entry(pending_index);retained.update(pending_entry_anchor_preserved=True,
                pending_entry_stage_progress=pending['entry_stage_progress'],pending_source_output=pending['source_output'])
            choices.insert(0,retained)
        return choices
    for task,mode in sorted(targets.items()):
        rid=mode['robot_id'];tool=mode['tool_symbol']
        physical_mount=np.asarray({**mounts,**mounts['variants'][tool]}['zero_tool_to_robot_matrix'])
        tools=[tool,*[name for name,variant in mounts['variants'].items()if name!=tool
            and np.array_equal(np.asarray({**mounts,**variant}['zero_tool_to_robot_matrix']),physical_mount)]]
        # Gun-off port selection does not change this physical tool. Evaluate
        # each outlet's actual 50 mm point, not the old mode's outlet alone.
        reference=ReferenceCurve.from_dict(source_curves[task])
        allowed=[r for r,p in profile['robots'].items()if evaluate_owner(np.asarray(reference.source_points_m).tolist(),r,
            [row[3]for row in p['world_from_base_zero_m'][:3]],policy)['allowed']]
        groups=[outlet_entries(task,r,name)for r in allowed for name in tools]
        groups.sort(key=lambda entries:min((e['distance_to_reference_m']for e in entries),default=float('inf')))
        choices=[items[rank]for rank in range(3)for items in groups if rank<len(items)]
        tasks.append(dict(task_id=task,robot_id=rid,old_mode_id=mode.get('mode_id'),tool_symbol=tool,
            evaluated_tool_symbols=tools,
            evaluated_robot_ids=allowed,
            source_task_reference=mode.get('source_task_reference',mode.get('process',{}).get('reference_revision')),entry_candidates=choices,
            reference_process_mode_verified='process'in mode,current_process_mode_verified=False,current_entry_connected=False,
            proposal='continuously_approach_original_curve_from_reachable_tool_pose_then_follow_original_order'))
    result=dict(schema='reachable_initial_corridor_mode_seeds/v1',profile_id=packet['profile_id'],ownership_policy=policy.to_dict(),
        **({k:packet[k]for k in ('assignment_id','candidate_request_id')if k in packet}),source_packet=source_packet,
        tasks=tasks,anchors=list(anchors.values()),geometry_queries=0,
        selection_scope='all_disconnected'if all_disconnected else('outside_current_component_requests'if outside_request_components else'current_component_requests'),
        original_source_curves_unchanged=True,new_process_modes_generated=False,
        deferred_previous_entry_count=len(tried),
        note='Entry anchors have actual retained initial paths. Their connection to the source curve remains to be solved.')
    return result

if __name__=='__main__':main()
