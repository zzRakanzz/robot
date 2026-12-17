"""Bridge disconnected retained air-route components without moving process curves."""
from pathlib import Path
import json,heapq,itertools,argparse
import numpy as np

PAPER=Path(__file__).resolve().parents[1]
ROOT=PAPER.parents[2]
OUT=PAPER/'results/current_reachable_assignment/stable_cycle_assignment_9a4fecbd'
RUN=PAPER/'results/current_reachable_assignment/runs/paper_closed_loop/9a4fecbd9bf64b4baaa6a3b8191c2fbe'
BACKEND=ROOT/'outputs/共轨已验批次回放候选_20261126/desktop/package-resources/workspace/abb_planner_release/backend'
SPEED=np.array([.35,2.61799,2.61799,2.61799,6.45772,5.75959,6.64970])

def read(p):return json.loads(Path(p).read_text('utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,separators=(',',':')),'utf-8')
def compact_provenance(value):
    if isinstance(value,dict):
        return {k:compact_provenance(v)for k,v in value.items()if k not in
            {'q7','time_s','tool_symbols','static_components','source_static_components','edge_receipts','observations'}}
    if isinstance(value,list):return [compact_provenance(v)for v in value]
    return value

def additional_air(profile,output=OUT):
    result=[];omitted=[]
    for fn in ('alternative_process_proposals.json','owner_transfer_proposals.json'):
        for proposal in read(PAPER/'results'/fn)['proposals']:
            rid=proposal['robot_id'];lo,hi=profile['robots'][rid]['rail_bounds_e1_m']
            for citation in proposal['exact_historical_geometry_proofs']:
                file=ROOT/citation['file'];proof=read(file)
                phases=proof.get('phases') or read(file.with_name('candidate.json'))['phases']
                if phases['dispense']['q']!=proposal['q7']:continue
                for phase,raw in phases.items():
                    if phase=='dispense':continue
                    observations=[o for o in proof['observations']if o['phase']==phase]
                    if not observations:continue
                    # The receipt contains the actual original samples, not just a pass label.
                    if any(o['self_m']<.001 or min(o['vehicle_by_shift_m'].values())<.001 for o in observations):
                        omitted.append(dict(task=proposal['task_id'],phase=phase,reason='original_air_has_clearance_violation'));continue
                    # A boundary observation may carry the adjacent process label.
                    # Body/self evidence belongs to its physical q, not the phase name.
                    all_clear=[o for o in proof['observations']if o['self_m']>=.001 and min(o['vehicle_by_shift_m'].values())>=.001]
                    observed=np.asarray([o['q']for o in all_clear]);q=raw['q'];times=raw['t_s']
                    nodes=[bool(np.any(np.max(np.abs(observed-np.asarray(v)),axis=1)<1e-12))for v in q]
                    segments=[];chain=[];chain_times=[];chain_sources=[]
                    def commit():
                        if len(chain)>=2:segments.append((list(chain),list(chain_times),list(chain_sources)))
                        chain.clear();chain_times.clear();chain_sources.clear()
                    for i,(a,b)in enumerate(zip(q,q[1:])):
                        if not(nodes[i]and nodes[i+1]):commit();continue
                        delta=b[0]-a[0]
                        if delta==0:
                            if not lo<=a[0]<=hi:commit();continue
                            u,v=0.,1.
                        else:
                            bounds=sorted(((lo-a[0])/delta,(hi-a[0])/delta));u=max(0.,bounds[0]);v=min(1.,bounds[1])
                            if v<=u:commit();continue
                        def point(alpha):
                            if alpha==0:return list(a)
                            if alpha==1:return list(b)
                            state=(np.asarray(a)+(np.asarray(b)-a)*alpha).tolist()
                            state[0]=min(hi,max(lo,state[0]));return state
                        first,last=point(u),point(v);ta=times[i]+(times[i+1]-times[i])*u;tb=times[i]+(times[i+1]-times[i])*v
                        if chain and chain[-1]!=first:commit()
                        if not chain:chain.append(first);chain_times.append(ta)
                        chain.append(last);chain_times.append(tb)
                        chain_sources.append(dict(source_file=str(file),phase=phase,source_robot_id=proof['robot'],
                            target_robot_id=rid,first_node=i,last_node=i+1,source_alpha=[u,v],
                            original_edge_endpoint_observations=True,boundary_state_query_required=u>0 or v<1,
                            fixed_e1_interval_m=[lo,hi],source_mode_id=proposal['proposal_id']))
                        if v<1:commit()
                    commit()
                    for index,(cq,ct,cs)in enumerate(segments):
                        result.append(dict(robot_id=rid,tool_symbol=proposal['tool_symbol'],
                            air_path_id=f"historical_extra:{proposal['proposal_id']}:{phase}:domain_clip:{index}",
                            q7=cq,time_s=[v-ct[0]for v in ct],source_slices=cs,
                            static_component=dict(time_invariant_body_self_available=True,
                                original_observation_count=len(observations),current_sampling_gap_check_required=True,
                                boundary_state_query_required=any(s['boundary_state_query_required']for s in cs),
                                source_pose_fingerprint=proof['pose_fingerprint'],original_receipt=str(file)),
                            joint_verified=False,glue_on=False,original_edge_time_proportions_retained=True))
                break
    write(output/'additional_historical_air_paths.json',dict(paths=result,omitted=omitted,geometry_queries=0))
    return result

def build_graph(paths):
    graphs={};edges=[]
    for path in paths:
        rid=path['robot_id'];graph=graphs.setdefault(rid,{})
        q=path['q7'];time=path['time_s'];tools=path.get('tool_symbols',[path['tool_symbol']]*len(q))
        source=path.get('proposal_id',path.get('materialized_id',path.get('air_path_id')))
        for i,(a,b) in enumerate(zip(q,q[1:])):
            a,b=tuple(a),tuple(b);dt=time[i+1]-time[i]
            if a==b:continue
            if dt<=0:raise ValueError((source,i,'nonpositive source duration'))
            previous=graph.get(a,{}).get(b)
            if previous is not None and previous[0]<=dt:continue
            provenance=path.get('source_slices',[])
            if len(provenance)==len(q)-1:provenance=[provenance[i]]
            provenance=compact_provenance(provenance)
            edge=dict(robot_id=rid,q7=[list(a),list(b)],time_s=[0.,dt],tool_symbols=[tools[i],tools[i+1]],
                source_path_id=source,source_first_node=i,source_last_node=i+1,
                source_slices=provenance,static_component=path.get('static_component')if source and source.startswith('historical_extra:')else None)
            eid=len(edges);edges.append(edge)
            for u,v,reverse in ((a,b,False),(b,a,True)):
                previous=graph.setdefault(u,{}).get(v)
                if previous is None or dt<previous[0]:graph[u][v]=(dt,eid,reverse)
                graph.setdefault(v,{})
    return graphs,edges

def dijkstra(graph,start):
    d={start:0.};previous={};queue=[(0.,start)]
    while queue:
        cost,node=heapq.heappop(queue)
        if cost!=d[node]:continue
        for nxt,(dt,eid,reverse) in graph.get(node,{}).items():
            new=cost+dt
            if new<d.get(nxt,float('inf')):
                d[nxt]=new;previous[nxt]=(node,eid,reverse);heapq.heappush(queue,(new,nxt))
    return d,previous

def materialize(previous,start,end,edges,tool,reverse=False):
    route=[];node=end
    while node!=start:
        parent,eid,back=previous[node];route.append((eid,back));node=parent
    route.reverse()
    if reverse:route=[(eid,not back)for eid,back in reversed(route)]
    q=[list(end if reverse else start)];time=[0.];symbols=[tool];slices=[];events=[]
    for eid,back in route:
        edge=edges[eid];i,j=(1,0)if back else(0,1)
        if symbols[-1]!=edge['tool_symbols'][i]:
            events.append(dict(time_s=time[-1],q7=q[-1],from_tool=symbols[-1],to_tool=edge['tool_symbols'][i],glue_on=False))
            symbols[-1]=edge['tool_symbols'][i]
        q.append(edge['q7'][j]);time.append(time[-1]+edge['time_s'][-1]);symbols.append(edge['tool_symbols'][j])
        slices.append(dict(edge,reverse=back,source_node_indices=[edge['source_first_node']+i,edge['source_first_node']+j]))
    return dict(q7=q,time_s=time,tool_symbols=symbols,nozzle_selection_events=events,source_slices=slices,
        original_geometric_edges_retained=True,current_sampling_gap_check_required=len(q)>1,current_joint_verified=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--suffix',default='');ap.add_argument('--study-directory',type=Path);args=ap.parse_args()
    suffix=args.suffix;output=args.study_directory or OUT
    profile=read(PAPER/'results/independent_rail_station_profile_current/profile.json')
    packet=read(output/'required_bridge_batch.json');paths=read(RUN/'transfer_paths.json')
    paths.extend(read(BACKEND/'paper_algorithm_inputs/auxiliary_air_paths.json')['paths'])
    extra=additional_air(profile,output);paths.extend(extra)
    modes=read(output/'full_task_mode_menu.json')if args.study_directory else read(RUN/'selected_modes.json')
    for mode in modes:
        paths.append(dict(robot_id=mode['robot_id'],tool_symbol=mode['tool_symbol'],**mode['process'],
            air_path_id=mode['mode_id'],static_component=mode['static_component'],
            source_slices=[dict(mode_id=mode['mode_id'],process_curve_traversed_gun_off=True)]))
    graphs,edges=build_graph(paths);summary=[]
    for request in packet['requests']:
        graph=graphs[request['robot_id']];start=tuple(request['source_q7']);goal=tuple(request['target_q7'])
        sd,sp=dijkstra(graph,start);td,tp=dijkstra(graph,goal)
        left=list(sd);right=list(td);right_array=np.asarray(right)/SPEED
        candidates=[]
        for offset in range(0,len(left),32):
            distance=np.max(np.abs(np.asarray(left[offset:offset+32])[:,None,:]/SPEED-right_array[None,:,:]),axis=2)
            for i,row in enumerate(distance):
                for j in np.argsort(row)[:4]:
                    a,b=left[offset+i],right[int(j)]
                    candidates.append((float(row[j]),sd[a]+td[b],a,b))
        candidates.sort();chosen=[];seen=set()
        for metric,cost,a,b in candidates:
            bucket=tuple(np.rint(np.r_[np.asarray(a)/SPEED,np.asarray(b)/SPEED]/.05).astype(int))
            if bucket in seen:continue
            seen.add(bucket)
            prefix=materialize(sp,start,a,edges,request['source_tool_symbol'])
            tail=materialize(tp,goal,b,edges,request['target_tool_symbol'],reverse=True)
            chosen.append(dict(source_q7=list(a),q7=list(b),axis_time_lower_bound_s=metric,
                retained_duration_s=cost,retained_prefix_from_source=prefix,retained_tail_to_target=tail))
            if len(chosen)>=12:break
        request['bidirectional_experience_seeds']=chosen
        summary.append(dict(bridge_id=request['bridge_id'],source_component_nodes=len(sd),target_component_nodes=len(td),
            shortest_new_bridge_axis_lower_bound_s=chosen[0]['axis_time_lower_bound_s'],
            old_one_sided_lower_bound_s=request['nearest_retained_tail_seeds'][0]['axis_time_lower_bound_s'],
            prefix_nodes=len(chosen[0]['retained_prefix_from_source']['q7']),tail_nodes=len(chosen[0]['retained_tail_to_target']['q7'])))
    packet.update(schema='bidirectional_experience_bridge_requests/v1',fresh_geometry_queries=0,experience_edges=edges)
    selected_ids=({row['mode_id']for chain in read(output/'full_task_reordered_master.json')['robot_chains'].values()for row in chain}
        if args.study_directory else{row['mode_id']for row in read(RUN/'result.json')['assignments']})
    packet['task_modes']=[dict(task_id=m['task_id'],robot_id=m['robot_id'],mode_id=m['mode_id'],
        process_first_q7=m['process']['q7'][0],process_last_q7=m['process']['q7'][-1])
        for m in modes if m['mode_id']in selected_ids]
    packet['initial_states']={robot:dict(q7=row['initial_q7'])for robot,row in profile['robots'].items()}
    write(output/f'bidirectional_bridge_batch{suffix}.json',packet)
    write(output/f'bidirectional_bridge_summary{suffix}.json',dict(extra_air_paths=len(extra),graph_edges=len(edges),requests=summary))
    # Keep this evidence in the allocation menu as well as in this frozen batch.
    auxfile=BACKEND/'paper_algorithm_inputs/auxiliary_air_paths.json';aux=read(auxfile)
    byid={p['air_path_id']:p for p in aux['paths']}
    byid.update({p['air_path_id']:p for p in extra});aux['paths']=list(byid.values())
    aux['historical_alternative_air_path_count']=len(extra);write(auxfile,aux)
    direct=[]
    for request in packet['requests']:
        option=request['bidirectional_experience_seeds'][0]
        if option['source_q7']!=option['q7']:continue
        prefix=option['retained_prefix_from_source'];tail=option['retained_tail_to_target']
        offset=prefix['time_s'][-1];poses=prefix['q7']+tail['q7'][1:]
        times=prefix['time_s']+[offset+t for t in tail['time_s'][1:]]
        tools=prefix['tool_symbols']+tail['tool_symbols'][1:]
        events=list(prefix['nozzle_selection_events'])
        if prefix['tool_symbols'][-1]!=tail['tool_symbols'][0]:
            events.append(dict(time_s=offset,q7=tail['q7'][0],from_tool=prefix['tool_symbols'][-1],to_tool=tail['tool_symbols'][0],glue_on=False))
            tools[len(prefix['q7'])-1]=tail['tool_symbols'][0]
        events.extend(dict(e,time_s=offset+e['time_s'])for e in tail['nozzle_selection_events'])
        if tools[-1]!=request['target_tool_symbol']:
            events.append(dict(time_s=times[-1],q7=poses[-1],from_tool=tools[-1],to_tool=request['target_tool_symbol'],glue_on=False));tools[-1]=request['target_tool_symbol']
        direct.append(dict(**{k:request[k]for k in ('bridge_id','robot_id','source_task_id','target_task_id','source_q7','target_q7','source_tool_symbol','target_tool_symbol')},
            status='body_self_component_connected',method='same_retained_air_component',q7=poses,time_s=times,
            tool_symbols=tools,nozzle_selection_events=events,glue_on=[False]*len(poses),
            bridge_component_connected=True,fresh_bridge_sampling_verified=True,body_self_verified=False,
            fresh_body_self_observations=0,retained_prefix_sampling_pending=len(prefix['q7'])>1,retained_tail_sampling_pending=len(tail['q7'])>1,
            static_components=[dict(kind='retained_prefix',**prefix),dict(kind='retained_tail',**tail)],
            joint_verified=False,current_joint_verified=False,accepted=False))
    write(output/f'retained_graph_bridge_solutions{suffix}.json',dict(schema='actual_air_bridge_solutions/v1',run_id=packet['run_id'],
        profile_id=packet['profile_id'],assignment_id=packet['assignment_id'],records=direct,
        component_connected_count=len(direct),fresh_body_self_observations=0,current_joint_verified=False))
    print(json.dumps(dict(extra_air_paths=len(extra),graph_edges=len(edges),request_count=len(summary),
        already_graph_connected=len(direct),output=str(output)),ensure_ascii=False))

if __name__=='__main__':main()
