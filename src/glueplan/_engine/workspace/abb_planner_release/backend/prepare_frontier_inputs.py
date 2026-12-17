"""Pure graph preparation, not a connection planner or collision checker."""
from heapq import heappop, heappush
import numpy as np
from retained_air_graph import RetainedAirGraph

TARGET_SEED_POLICY='endpoint_min_rotation_axis_cost_diversity/v2'


def _distances(graph,robot,start):
    cost={start:0.};queue=[(0.,start)]
    while queue:
        d,q=heappop(queue)
        if cost[q]!=d:continue
        for nxt,(dt,_,_)in graph.graphs.get(robot,{}).get(q,{}).items():
            nd=d+dt
            if nd<cost.get(nxt,float('inf')):cost[nxt]=nd;heappush(queue,(nd,nxt))
    return cost


def prepare_initial_frontiers(edges,request,*,frontier_records,axis_limits,physical_tool_symbols):
    """Return (fronts, rejected, graph, source costs) without selecting tails.

    physical_tool_symbols must already be established by actual CAD+mount
    identity. frontier_records are actual prior safe-frontier q7 records, not
    IDs or directory filters. This function performs no FK/IK/geometry.
    """
    robot=request['robot_id'];limits=np.asarray(axis_limits,float)
    allowed=set(physical_tool_symbols)
    legal=lambda q:np.all(np.asarray(q)>=limits[:,0]) and np.all(np.asarray(q)<=limits[:,1])
    kept=[e for e in edges if e['robot_id']==robot
          and all(t in allowed for t in e['tool_symbols'])
          and all(legal(q)for q in e['q7'])]
    graph=RetainedAirGraph(kept)
    initial=tuple(request['source_q7']);source_cost=_distances(graph,robot,initial)
    fronts=[];seen=set();rejected=[]
    for row in frontier_records:
        q=tuple(map(float,row['q7']))
        if q in seen:continue
        seen.add(q)
        if q not in source_cost or not legal(q):
            rejected.append(dict(q7=list(q),reason='not_in_legal_registered_initial_component'));continue
        prefix_request=dict(request,target_q7=list(q),target_tool_symbol=request['source_tool_symbol'])
        path=row.get('registered_initial_path')
        if path is None:path=graph.connect(prefix_request)['static_components'][0]
        if tuple(path['q7'][0])!=initial or tuple(path['q7'][-1])!=q:
            raise ValueError('A supplied initial prefix must keep its exact endpoints')
        fronts.append(dict(q7=list(q),initial_path_cost_s=path['time_s'][-1],
          registered_initial_path=path,frontier_source=row.get('source_reference',row.get('node_id'))))
    return fronts,rejected,graph,source_cost


def prepare_frontier_inputs(edges, request, *, frontier_records, axis_limits,
                            axis_speeds, axis_resolution,
                            physical_tool_symbols, maximum_target_seeds=8):
    """Build independent exact-node source/target pools from caller evidence."""
    robot=request['robot_id'];target=tuple(request['target_q7'])
    speed=np.asarray(axis_speeds,float);res=np.asarray(axis_resolution,float)
    fronts,rejected,graph,source_cost=prepare_initial_frontiers(edges,request,
        frontier_records=frontier_records,axis_limits=axis_limits,physical_tool_symbols=physical_tool_symbols)
    target_cost=_distances(graph,robot,target)
    if not fronts:return dict(status='no_actual_initial_frontier_records',initial_frontier_targets=[],seed_frontiers=[])
    F=np.asarray([f['q7']for f in fronts]);selected=[target];reason={target:'original target endpoint'}
    # Reserve one actual target-component state with the least rotational
    # change to any genuine initial front. It is not synthesized or mirrored.
    def rotation_rank(q):
        delta=abs(F-np.asarray(q))/speed
        return(float(np.min(np.max(delta[:,1:],axis=1))),
            float(np.min(np.max(delta,axis=1))),target_cost[q],q)
    rotation_seed=min(target_cost,key=rotation_rank)
    if rotation_seed not in selected and len(selected)<maximum_target_seeds:
        selected.append(rotation_seed);reason[rotation_seed]='least rotational change to actual initial front'
    legacy=graph.connection_seeds(request,limit=max(12,maximum_target_seeds),axis_speeds=speed)
    distinct=lambda q:all(float(np.linalg.norm((np.asarray(q)-x)/res))>=3. for x in selected)
    for s in legacy:
        q=tuple(s['q7'])
        if q not in selected and distinct(q):selected.append(q);reason[q]='retained graph axis/cost candidate'
        if len(selected)>=min(5,maximum_target_seeds):break
    ranked=sorted(target_cost,key=lambda q:(float(np.min(np.max(abs(F-q)/speed,axis=1))),target_cost[q],q))
    for q in ranked:
        if q not in selected and distinct(q):selected.append(q);reason[q]='closest actual frontier with seven-axis diversity'
        if len(selected)>=min(6,maximum_target_seeds):break
    while len(selected)<min(maximum_target_seeds,len(target_cost)):
        candidates=[q for q in target_cost if q not in selected]
        q=max(candidates,key=lambda q:(min(float(np.linalg.norm((np.asarray(q)-x)/res))for x in selected),-target_cost[q],q))
        selected.append(q);reason[q]='actual graph-node diversity with real tail cost'
    seeds=[]
    for q in selected:
        tail_request=dict(request,source_q7=list(q),source_tool_symbol=request['target_tool_symbol'])
        tail=graph.connect(tail_request)['static_components'][0]
        seeds.append(dict(q7=list(q),tail_path_cost_s=target_cost[q],target_tail_path=tail,selection_reason=reason[q]))
    return dict(status='frontier_inputs_prepared_only',initial_frontier_targets=fronts,seed_frontiers=seeds,
       target_seed_policy_id=TARGET_SEED_POLICY,
       source_component_node_count=len(source_cost),target_component_node_count=len(target_cost),
       retained_frontier_record_count=len(fronts),rejected_frontier_records=rejected,
       source_target_pairs_not_prelocked=True,new_geometry_queries=0,complete_bridge=False,accepted=False)
