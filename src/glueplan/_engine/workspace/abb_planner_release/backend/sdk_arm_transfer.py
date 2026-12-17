"""Probe an arm substitution by splicing two directed, gun-off graph walks.

The caller supplies one physical tool group at a time. The result carries no
acceptance flags: transition samples, the batch clock and peers need review.
"""
from collections import defaultdict
from heapq import heappop,heappush
from math import isfinite
from sdk_gate_exchange import _tools,paths_of,_join
from sdk_candidate_expansion import removable_excursions
from shared_route_common_time import fingerprint


def _walks(paths,start,*,towards):
    graph=defaultdict(list)
    for k,path in enumerate(paths):
        qs=path['q7'];ts=path['time_s']
        if len(qs)!=len(ts) or len(_tools(path))!=len(ts):raise ValueError('incomplete edge')
        flags=path['glue_on']
        if flags is not False and (len(flags)!=len(ts) or any(flags)):raise ValueError('gun on during transfer')
        for i,(a,b) in enumerate(zip(qs,qs[1:])):
            if a==b:continue
            dt=ts[i+1]-ts[i]
            if not isfinite(dt) or dt<=0:raise ValueError('invalid air time')
            if towards:a,b=b,a
            graph[tuple(a)].append((tuple(b),dt,k,i))
    root=tuple(start);queue=[(0.,root)];dist={root:0.};parent={}
    while queue:
        cost,q=heappop(queue)
        if cost!=dist[q]:continue
        for nxt,dt,k,i in graph.get(q,()):
            if dist.get(nxt,float('inf'))>cost+dt:
                dist[nxt]=cost+dt;parent[nxt]=(q,k,i)
                heappush(queue,(cost+dt,nxt))
    def walk(end):
        node=tuple(end);steps=[]
        while node!=root:
            node,k,i=parent[node];steps.append((k,i))
        return steps if towards else steps[::-1]
    return dist,walk


def _network(paths,extra,rid,physical_groups,tool):
    if tool not in physical_groups:return []
    selected=physical_groups[tool]
    def compatible(path):
        return all(t in physical_groups and physical_groups[t]==selected for t in _tools(path))
    if not all(map(compatible,paths)):return []
    return paths+[p for p in extra if p['robot_id']==rid and compatible(p)
                   and p.get('body_self_verified') and p.get('static_component',{}).get('current_required_sampling_complete')]


def insertions(components,execution,mode,extra,*,physical_groups):
    rid=mode['robot_id'];task=mode['task_id'];tool=mode['tool_symbol']
    owners=[(r,i) for r,ops in components['robot_chains'].items()
            for i,op in enumerate(ops) if op['task_id']==task]
    if len(owners)!=1:raise ValueError('Expected one active task')
    donor,index=owners[0]
    if rid==donor or not components['robot_chains'][rid] or len(components['robot_chains'][donor])<2:return []
    if not(mode.get('body_self_verified') and mode.get('whole_process_reachable')
           and mode.get('static_component',{}).get('current_required_sampling_complete')):return []
    loop=removable_excursions(components,execution).get(task)
    if loop is None:return []
    paths=paths_of(components,rid)
    network=_network(paths,extra,rid,physical_groups,tool)
    if not network:return []
    process=mode['process'];ts=process['time_s']
    before,left=_walks(network,process['q7'][0],towards=True)
    after,right=_walks(network,process['q7'][-1],towards=False)
    ops=components['robot_chains'][rid]
    waits=execution.get('air_node_waits_s',{}).get(rid,{})
    candidates=[]
    for k,path in enumerate(paths):
        label='air:'+rid+':'+ops[k]['task_id'] if k<len(ops) else 'exit:'+rid
        if waits.get(label):continue
        q0,q1=map(tuple,(path['q7'][0],path['q7'][-1]))
        if q0 not in before or q1 not in after:continue
        added=before[q0]+ts[-1]-ts[0]+after[q1]-(path['time_s'][-1]-path['time_s'][0])
        candidates.append(dict(task_id=task,from_robot=donor,to_robot=rid,remove_index=index,
            insert_index=k,loop=loop,donor_motion_s=loop['donor_motion_s'],receiver_added_s=added,
            incoming=left(q0),outgoing=right(q1),mode_id=mode['mode_id'],joint_verified=False))
    return sorted(candidates,key=lambda c:c['receiver_added_s'])

def _trace(network,steps,start,end,tool):
    qs=[start];times=[0.];tools=[]
    for k,i in steps:
        p=network[k];labels=_tools(p)
        if p['q7'][i]!=qs[-1]:raise ValueError('Disconnected walk')
        if tools:tools[-1]=labels[i]
        else:tools.append(labels[i])
        qs.append(p['q7'][i+1]);tools.append(labels[i+1])
        times.append(times[-1]+(p['time_s'][i+1]-p['time_s'][i]))
    if qs[-1]!=end:raise ValueError('Wrong transfer endpoint')
    return dict(q7=qs,time_s=times,tool_symbols=tools or [tool],tool_symbol=tools[-1] if tools else tool,
                glue_on=[False]*len(qs),candidate_kind='arm_transfer_probe',joint_verified=False,
                accepted=False,body_self_verified=False,source_slices=steps)


def probe(components,mode,extra,physical_groups,row):
    src=row['from_robot'];dst=row['to_robot'];task=mode['task_id']
    i=row['remove_index'];j=row['insert_index'];cut=row['loop']
    if (dst!=mode['robot_id'] or mode['mode_id']!=row['mode_id'] or
            components['robot_chains'][src][i]['task_id']!=task):raise ValueError('Stale substitution')
    paths=paths_of(components,dst)
    network=_network(paths,extra,dst,physical_groups,mode['tool_symbol'])
    if not network:raise ValueError('Tool group differs')
    entry,exit_q=mode['process']['q7'][0],mode['process']['q7'][-1]
    air=paths[j]
    incoming=_trace(network,row['incoming'],air['q7'][0],entry,mode['tool_symbol'])
    outgoing=_trace(network,row['outgoing'],exit_q,air['q7'][-1],mode['tool_symbol'])
    skip=_join(paths_of(components,src),(i,cut['in_node']),(i+1,cut['out_node']))
    chains=dict(components['robot_chains']);exits={x['robot_id']:x for x in components['final_exits']}
    a=list(chains[src]);b=list(chains[dst])
    a.pop(i)
    b.insert(j,dict(task_id=task,robot_id=dst,mode_id=mode['mode_id'],tool_symbol=mode['tool_symbol'],
                    process=mode['process'],static_component=mode['static_component'],
                    incoming_air_path=incoming,incoming_bridge_id=None))
    for r,ops,k,path in [(src,a,i,skip),(dst,b,j+1,outgoing)]:
        if k<len(ops):ops[k]=dict(ops[k],incoming_air_path=path,incoming_bridge_id=None)
        else:exits[r]=dict(exits[r],task_id=ops[-1]['task_id'],path=path)
        chains[r]=[dict(op,order=n+1)for n,op in enumerate(ops)]
    return dict(robot_chains=chains,final_exits=list(exits.values()),accepted=False,joint_verified=False,
        run_id='arm_transfer_probe_'+fingerprint([components['run_id'],row,incoming,outgoing]),
        requires_new_assignment=True)

