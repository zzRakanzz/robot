"""Shortest gun-off connection through an explicitly qualified motion graph.

Receipts remain attached to every directed edge. Reversing a static edge
reuses its body/self observations; robot-peer timing acceptance is never reused.
This primitive does not change original processing paths or their ownership.
"""
from hashlib import sha256
from heapq import heappop, heappush
from math import isfinite
import json

def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def advancing_pivot(result, unresolved, along_tasks):
    """Finish a promising window traversal before planning its neighbours."""
    feedback = result.get('air_connection_feedback') or {}
    last = result.get('repair_task_selection') or {}
    task = feedback.get('target_task_id')
    pivot = feedback.get('aperture_pivot') or {}
    if (task not in unresolved or task not in along_tasks or
            task != last.get('selected_task_id') or pivot.get('status') != 'pending'):
        return None
    previous = last.get('pivot_progress') or {}
    edges = (pivot.get('complete_edges') or [0])[-1]
    # Allow one closing turn for the same advancing path with just one edge left.
    path=pivot.get('path_digest')
    closing=bool(path and path==previous.get('path_digest') and pivot.get('path_edges')==edges+1)
    if (previous.get('extensions', 0) >= 2+int(closing) or edges <= previous.get('edges', 0)
            or previous.get('path_digest',path)!=path
            or previous.get('trial', pivot['trials']) != pivot['trials']):
        return None
    return dict(task=task, edges=edges, trial=pivot['trials'],path_digest=path,
                extensions=previous.get('extensions', 0)+1)


def shortest_retained_air_path(paths, source_q, target_q, *, robot_id,
                               start_tool, end_tool, tool_groups,
                               rail_cost_s_per_m=0.):
    if rail_cost_s_per_m<0 or not isfinite(rail_cost_s_per_m):
        raise ValueError('Nonnegative finite rail penalty required')
    # Each supplied entry must be accompanied by an explicit current static proof.
    nodes={};graph={};edges=[]
    def key(q,tool):
        value=(tuple(q),tool_groups[tool]);nodes[value]=list(q);return value
    source=key(source_q,start_tool);target=key(target_q,end_tool)
    for item in paths:
        p=item['path'];proof=item['static_receipt']
        if item['robot_id']!=robot_id:continue
        if proof.get('status')!='passed':continue
        qs,ts=p['q7'],p['time_s'];tools=p.get('tool_symbols')or[p['tool_symbol']]*len(qs)
        for i,(a,b,ta,tb)in enumerate(zip(qs,qs[1:],ts,ts[1:])):
            dt=tb-ta
            if dt<0 or (dt==0 and a!=b):raise ValueError('Bad retained timing')
            if tool_groups[tools[i]]!=tool_groups[tools[i+1]]:
                continue # Physical replacement is not an automatic zero-time switch.
            for reverse in (False,True):
                qa,qb=(b,a)if reverse else(a,b);aa,bb=(tools[i+1],tools[i])if reverse else(tools[i],tools[i+1])
                first,last=key(qa,aa),key(qb,bb);rail=abs(qb[0]-qa[0])
                e=dict(first=first,last=last,time_s=dt,rail_m=rail,source_path_id=p.get('proposal_id',p.get('mode_id')),
                    source_edge=i,reversed_as_air=reverse,tool_symbols=[aa,bb],static_receipt=proof)
                slot=len(edges);edges.append(e);graph.setdefault(first,[]).append(slot)
    best={source:(0.,0.,0)};parents={};heap=[(0.,0.,0,0,source)];serial=1
    while heap:
        cost,rail,count,_,node=heappop(heap)
        if (cost,rail,count)!=best[node]:continue
        if node==target:break
        for slot in graph.get(node,[]):
            e=edges[slot];score=(cost+e['time_s']+rail_cost_s_per_m*e['rail_m'],rail+e['rail_m'],count+1)
            if e['last']not in best or score<best[e['last']]:
                best[e['last']]=score;parents[e['last']]=(node,slot)
                heappush(heap,(*score,serial,e['last']));serial+=1
    if target not in best:return dict(status='disconnected',nodes=len(nodes),directed_edges=len(edges),accepted=False)
    selected=[];at=target
    while at!=source:at,slot=parents[at];selected.append(edges[slot])
    selected.reverse();q=[source_q];times=[0.];tools=[start_tool];receipts=[]
    for e in selected:
        tool_a,tool_b=e['tool_symbols']
        if tools[-1]!=tool_a:
            q.append(q[-1]);times.append(times[-1]);tools.append(tool_a)
        q.append(nodes[e['last']]);times.append(times[-1]+e['time_s']);tools.append(tool_b)
        receipts.append({k:v for k,v in e.items()if k not in('first','last')})
    if tools[-1]!=end_tool:q.append(q[-1]);times.append(times[-1]);tools.append(end_tool)
    return dict(status='retained_static_path',nodes=len(nodes),directed_edges=len(edges),
        path=dict(robot_id=robot_id,tool_symbol=end_tool,source_tool_symbol=start_tool,
            proposal_id='retained_graph_reoptimization:'+digest([source_q,target_q,receipts,rail_cost_s_per_m]),
            q7=q,time_s=times,tool_symbols=tools,glue_on=[False]*len(q),
            candidate_kind='shared_retained_static_motion_graph',static_geometry_path_reused=True,
            accepted=False,joint_verified=False,current_connection_verified=False),
        static_edge_sources=receipts,rail_cost_s_per_m=rail_cost_s_per_m,
        duration_s=times[-1],rail_travel_m=best[target][1],
        peer_reverification_required=True,accepted=False,joint_verified=False)
