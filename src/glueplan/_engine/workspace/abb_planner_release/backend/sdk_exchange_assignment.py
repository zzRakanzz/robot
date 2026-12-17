"""Compile an exchanged task order into a new allocation and static evidence.

An existing body/self result can follow a multiset of directed sample edges.
A peer clearance result can never follow a change of order or release.
"""
from collections import Counter
from copy import deepcopy
from math import ceil, fsum
from uuid import uuid4
from sdk_gate_exchange import exchange, paths_of, _tools
from shared_route_common_time import fingerprint, motion_path_id


def _edge_counts(paths):
    out=Counter()
    for path in paths:
        times=path['time_s'];q=path['q7'];tools=_tools(path)
        if (not q or any(path['glue_on']) or
            not len(q)==len(times)==len(tools)==len(path['glue_on'])):
            raise ValueError('Only complete gun-off trajectories can change order')
        for i,(a,b) in enumerate(zip(q,q[1:])):
            dt=times[i+1]-times[i]
            if dt<=0:raise ValueError('Non-increasing travel clock')
            n=max(1,ceil(dt/.025),ceil(abs(b[0]-a[0])/.004),
                  *(ceil(abs(u-v)/.01) for u,v in zip(a[1:],b[1:])))
            out[tuple(a),tuple(b),tools[i],tools[i+1],n]+=1
    return out


def _motions(components):
    for r,ops in components['robot_chains'].items():
        for op in ops:
            yield r,'process',op['task_id'],dict(op['process'],tool_symbol=op['tool_symbol'])
            yield r,'incoming_air',op['task_id'],op['incoming_air_path']
    for row in components['final_exits']:
        yield row['robot_id'],'final_exit',row['task_id'],row['path']


def exchange_receipt(source,target,receipt,*,source_physical,current_physical):
    if (not source_physical or source_physical!=current_physical or
        not receipt['profile_id']==source['profile_id']==target['profile_id'] or
        receipt['assignment_id']!=source['assignment_id'] or
        receipt['execution_component_run_id']!=source['run_id'] or
        receipt['status']!='complete' or receipt['selected_bridge_path_ids'] or
        target['assignment_id']==source['assignment_id'] or
        set(source['robot_chains'])!=set(target['robot_chains'])):
        raise ValueError('Static evidence requires identical station and the original verified allocation')
    expected=Counter((r,k,t,motion_path_id(r,p)) for r,k,t,p in _motions(source))
    verified=Counter((x['robot_id'],x['kind'],x['task_id'],x['motion_path_id'])
                     for x in receipt['components'] if x['status']=='passed')
    if expected!=verified or sum(expected.values())!=len(receipt['components']):
        raise ValueError('Source receipt differs from actual motions')
    def processes(plan,r):
        return Counter((op['task_id'],op['mode_id'],op['tool_symbol'],fingerprint(op['process']))
                       for op in plan['robot_chains'][r])
    counts={}
    for r in source['robot_chains']:
        if processes(source,r)!=processes(target,r):
            raise ValueError('Processing mode, ownership or motion changed')
        if not source['robot_chains'][r]:continue
        old=paths_of(source,r);new=paths_of(target,r)
        if old==new:continue
        edges=_edge_counts(old)
        if edges!=_edge_counts(new):
            raise ValueError('Directed edges, tools or required sampling changed')
        counts[r]=sum(edges.values())
    proof=fingerprint(receipt)
    rows=[]
    for r,k,t,path in _motions(target):
        rows.append(dict(robot_id=r,kind=k,task_id=t,motion_path_id=motion_path_id(r,path),
                         status='passed',source=dict(schema='unchanged_directed_samples/v1',
                         source_receipt_sha256=proof,moving_peer_evidence_inherited=False)))
    return dict(schema='selected_execution_static_receipt/v1',status='complete',components=rows,
                assignment_id=target['assignment_id'],execution_component_run_id=target['run_id'],
                profile_id=target['profile_id'],source_receipt_sha256=proof,
                physical_components_sha256=fingerprint(current_physical),exchanged_edges=counts,
                selected_bridge_path_ids=[],geometry_queries=0,moving_peer_evidence_inherited=False)


def _bind_join(path,robot,source,target):
    tools=_tools(path)
    path.update(robot_id=robot,source_task_id=source['task_id'],target_task_id=target['task_id'],
                source_mode_id=source['mode_id'],target_mode_id=target['mode_id'],
                source_tool_symbol=tools[0],tool_symbol=tools[-1],
                proposal_id='gate_exchange:'+motion_path_id(robot,path),
                nozzle_selection_events=[dict(time_s=path['time_s'][i],q7=path['q7'][i],
                    from_tool=tools[i-1],to_tool=tools[i],gun_on=False)
                    for i in range(1,len(tools)) if tools[i]!=tools[i-1]])
    return path


def compile_exchange(components,master,proposal,constraint):
    """Build a distinct, unverified child. No original proof flags are copied."""
    r=proposal['changed_robot']
    if (proposal['source_assignment_id']!=components['assignment_id']
            or proposal['profile_id']!=components['profile_id']):
        raise ValueError('Exchange belongs to another station or parent')
    alt=exchange(components,r,proposal['cuts'])
    if (alt['run_id']!=proposal['component_run_id'] or
            {k:[x['task_id'] for x in ops] for k,ops in alt['robot_chains'].items()}!=proposal['order']):
        raise ValueError('Exchange order does not match the proposed cuts')
    updated=deepcopy(master)
    assignments=[];paths=[]
    for robot,ops in alt['robot_chains'].items():
        rows={row['task_id']:row for row in updated['robot_chains'][robot]}
        if len(rows)!=len(ops) or any(rows[o['task_id']]['mode_id']!=o['mode_id'] for o in ops):
            raise ValueError('Parent master and processing modes differ')
        if not ops:continue
        initial=dict(task_id='@initial',mode_id='initial:'+robot)
        prior=initial;clock=0.;chain=[]
        def link(path,src,dst):
            if path.get('candidate_kind')=='closed_exchange_probe':
                path=_bind_join(dict(path),robot,src,dst)
            paths.append(path)
            return dict(path_id=path['proposal_id'],duration_s=path['time_s'][-1]-path['time_s'][0],
                        rail_distance_m=fsum(abs(a[0]-b[0]) for a,b in zip(path['q7'],path['q7'][1:])),
                        duration_kind='directed_air_path',full_current_connection_verified=False)
        for i,op in enumerate(ops,1):
            row=rows[op['task_id']]
            transfer=link(op['incoming_air_path'],prior,op)
            components_by_mode=updated['mode_component_ids']
            transfer.update(source_task_id=prior['task_id'],target_task_id=op['task_id'],path_available=True,
                source_component_id=components_by_mode.get(prior['mode_id'],prior['mode_id']),
                target_component_id=components_by_mode[op['mode_id']])
            clock+=transfer['duration_s']
            t=op['process']['time_s']
            duration=t[-1]-t[0]
            row.update(transfer=transfer,process_start_s=clock,process_end_s=clock+duration,
                       processing_duration_s=duration,current_joint_verified=False)
            assignments.append(dict(row,order=i,processing_status='已有沿胶可达路线',transfer_status='换序后待共同时间核验'))
            chain.append(row);prior=op;clock+=duration
        updated['robot_chains'][robot]=chain
        out=next(x for x in updated['pending_final_exits'] if x['robot_id']==robot)
        out.update(link(paths_of(alt,robot)[-1],prior,initial),task_id=prior['task_id'])
        updated['robot_estimated_completion_s'][robot]=clock
        updated['robot_estimated_complete_cycle_s'][robot]=clock+out['duration_s']
    aid=fingerprint(dict(profile=components['profile_id'],assignments=assignments,constraint=constraint))
    if aid==components['assignment_id']:
        raise ValueError('No change of allocation')
    updated.update(assignment_id=aid,run_id=uuid4().hex,accepted=False,joint_verified=False,
                   estimated_process_chain_makespan_s=max(updated['robot_estimated_completion_s'].values()),
                   estimated_complete_cycle_makespan_s=max(updated['robot_estimated_complete_cycle_s'].values()))
    for key in ('directed_route_search','joint_sequence_refinement_moves','initial_chain_score','refined_chain_score','timed_pair_feedback'):
        updated.pop(key,None)
    return updated,assignments,paths

