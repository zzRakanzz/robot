"""Finite two-axis portal search using the caller's actual complete-edge oracle."""
import heapq
import numpy as np


def search_two_axis_portal(start_q7,axis_indices,grid_axes,goals,axis_speeds,edge_check,*,
        budget_available,on_edge=None,on_goal=None,heuristic_lower_bound=None):
    start=np.asarray(start_q7,float);axes=list(axis_indices);grid=[np.asarray(x,float)for x in grid_axes]
    speeds=np.asarray(axis_speeds,float)
    if start.shape!=(7,)or len(axes)!=2 or len(set(axes))!=2 or speeds.shape!=(2,)or np.any(speeds<=0):
        raise ValueError('Expected a real seven-axis start and two finite moving axes')
    if any(len(x)<2 or not np.isfinite(x).all()or np.any(np.diff(x)<=0)for x in grid):
        raise ValueError('Portal axes must be finite and strictly increasing')
    def key(q):
        node=tuple(int(np.argmin(abs(values-q[axis])))for axis,values in zip(axes,grid))
        if any(values[node[i]]!=q[axis]for i,(axis,values)in enumerate(zip(axes,grid))):
            raise ValueError('Exact start/goal coordinates must occur in the finite portal grid')
        if not np.array_equal(np.delete(q,axes),np.delete(start,axes)):
            raise ValueError('Non-search axes differ from the fixed actual portal posture')
        return node
    def pose(node):
        q=start.copy();q[axes]=[grid[0][node[0]],grid[1][node[1]]];return q.tolist()
    source=key(start);goal_keys={key(np.asarray(row['q7'],float)):row['goal_id']for row in goals}
    def heuristic(node):
        value=np.asarray([grid[0][node[0]],grid[1][node[1]]])
        axis_bound=min(float(np.max(abs((np.asarray([grid[0][n[0]],grid[1][n[1]]])-value)/speeds)))for n in goal_keys)
        extra=0. if heuristic_lower_bound is None else float(heuristic_lower_bound(pose(node)))
        if not np.isfinite(extra)or extra<0:raise ValueError('Heuristic lower bound must be finite and nonnegative')
        return max(axis_bound,extra)
    distance={source:0.};previous={};queue=[(heuristic(source),0.,source)];edge_cache={};found={};expanded=0
    while queue and budget_available():
        _,cost,node=heapq.heappop(queue)
        if cost!=distance[node]:continue
        expanded+=1
        if node in goal_keys and goal_keys[node]not in found:
            chain=[node]
            while chain[-1]!=source:chain.append(previous[chain[-1]][0])
            chain.reverse();row=dict(goal_id=goal_keys[node],q7=[pose(n)for n in chain],time_s=[distance[n]for n in chain])
            found[row['goal_id']]=row
            if on_goal:on_goal(row)
            if len(found)==len(goal_keys):break
        neighbours=[]
        for di,dj in((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
            other=node[0]+di,node[1]+dj
            if 0<=other[0]<len(grid[0])and 0<=other[1]<len(grid[1]):
                neighbours.append((heuristic(other),other))
        for _,other in sorted(neighbours):
            if not budget_available():break
            edge_key=tuple(sorted((node,other)))
            if edge_key not in edge_cache:
                answer=edge_check(pose(node),pose(other));edge_cache[edge_key]=answer
                if on_edge:on_edge(pose(node),pose(other),answer)
            answer=edge_cache[edge_key]
            if not answer['valid']:continue
            candidate=cost+answer['duration_s']
            if candidate<distance.get(other,float('inf')):
                distance[other]=candidate;previous[other]=(node,edge_key)
                heapq.heappush(queue,(candidate+heuristic(other),candidate,other))
    return dict(paths=list(found.values()),expanded_nodes=expanded,reached_nodes=len(distance),
        queried_edges=len(edge_cache),remaining_goal_ids=sorted(set(goal_keys.values())-set(found)),
        termination_reason='all_goals_connected'if len(found)==len(goal_keys)else'budget_exhausted'if not budget_available()else'finite_grid_frontier_exhausted',
        finite_grid_only=True,original_full_air_connection_completed=False)
