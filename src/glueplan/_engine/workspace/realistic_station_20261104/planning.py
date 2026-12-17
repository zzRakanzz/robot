"""Geometric motion primitives for the ABB source station."""
from __future__ import annotations

import numpy as np


def edge_samples(start, end, linear_step=.008, angular_step=.018):
    start,end=np.asarray(start),np.asarray(end)
    count=int(np.ceil(max(abs(end[0]-start[0])/linear_step,np.max(abs(end[1:]-start[1:]))/angular_step,1)))
    return np.linspace(start,end,count+1)


def densify(nodes, step=.012):
    result=[np.asarray(nodes[0],float)]
    for point in nodes[1:]:
        start=result[-1]
        count=max(1,int(np.ceil(np.linalg.norm(np.asarray(point)-start)/step)))
        result.extend(np.linspace(start,point,count+1)[1:])
    return np.asarray(result)


def connect(start, goal, safe, bounds, *, seed=11, attempts=900, fixed_rail=False):
    """Bidirectional RRT-Connect with checked linear joint-space edges."""
    start,goal=np.asarray(start,float),np.asarray(goal,float)
    if not safe(start) or not safe(goal): return None
    def edge(a,b): return all(safe(q) for q in edge_samples(a,b)[1:])
    if edge(start,goal): return [start,goal]
    trees=[([start],[-1]),([goal],[-1])];rng=np.random.default_rng(seed)
    bounds=np.asarray(bounds,float);scale=np.r_[1.5,np.ones(6)]

    def extend(tree,target):
        nodes,parents=tree
        nearest=int(np.argmin(np.linalg.norm((nodes-target)*scale,axis=1)))
        old=nodes[nearest];diff=target-old;dist=np.linalg.norm(diff*scale)
        if dist<1e-9: return nearest,True
        nxt=old+diff*min(1.,.22/dist)
        if not edge(old,nxt): return None,False
        nodes.append(nxt);parents.append(nearest)
        return len(nodes)-1,dist<=.22

    def backtrack(tree,i):
        nodes,parents=tree;path=[]
        while i>=0: path.append(nodes[i]);i=parents[i]
        return path[::-1]

    for i in range(attempts):
        j=i%2;one,two=trees[j],trees[1-j]
        sample=two[0][0].copy() if i%7==0 else rng.uniform(*bounds.T)
        if fixed_rail:sample[0]=start[0]
        n,_=extend(one,sample)
        if n is None:continue
        target=one[0][n]
        while True:
            m,reached=extend(two,target)
            if m is None:break
            if reached:
                a,b=backtrack(one,n),backtrack(two,m)
                result=a+b[-2::-1]
                return result if j==0 else result[::-1]
    return None


def stamp(arm, nodes, settings, *, dispensing):
    """Plan time from conservative per-edge kinematic speed bounds.

    For linear joint interpolation, tool point speed is bounded by rail speed
    plus the sum of axis rates times worst-case downstream lever lengths.
    The bound intentionally slows some moves and does not model acceleration.
    """
    nodes=np.asarray(nodes,float)
    rest_tool=arm.mount[:3,:3]@(arm.physical_tip+.05*arm.spray_axis)+arm.mount[:3,3]
    stations=np.vstack([arm.pivots,rest_tool]);lever=np.cumsum(np.linalg.norm(np.diff(stations,axis=0),axis=1)[::-1])[::-1]
    speed=settings['dispense_tcp_speed_limit_m_s' if dispensing else 'air_tcp_speed_limit_m_s']
    rates=np.r_[settings['planning_rail_speed_limit_m_s'],np.deg2rad(settings['planning_joint_speed_limits_deg_s'])]
    delta=np.abs(np.diff(nodes,axis=0));bound=delta[:,0]+delta[:,1:]@lever
    durations=np.maximum(bound/speed,np.max(delta/rates,axis=1))
    keep=np.r_[True,durations>1e-10]
    return np.cumsum(np.r_[0.,durations])[keep],nodes[keep]
