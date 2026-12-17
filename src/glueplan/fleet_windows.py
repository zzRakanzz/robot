"""Find simultaneous dispensing targets before scheduling the approaches."""
from bisect import bisect_right
from heapq import nsmallest
from itertools import combinations
from math import isfinite
import numpy as np
from .insertions import _check_clock


def aligned_targets(paths, pose, distance, *, margin=.007, limit=16,
                    prioritize_overlap=False):
    """Screen bead centres and rank compatible groups by ideal span.

    No target authorizes motion. The complete clock including all transfers
    still requires check_peers. Input paths must omit discretionary delays.
    """
    if not paths or not isfinite(margin) or margin<=0 or type(limit)!=int or limit<1:
        raise ValueError('Invalid window inputs')
    nodes={}
    for r,p in paths.items():
        _check_clock(p)
        nodes[r]=[]
        for e in p['events']:
            if e['phase']!='glue':
                continue
            t=(e['start']+e['end'])/2
            times=p['time_s']
            i=bisect_right(times,t)-1
            a,b=np.asarray(p['q7'][i:i+2],float)
            q=a+(b-a)*((t-times[i])/(times[i+1]-times[i]))
            nodes[r].append((t,e['end']-e['start'],e['task'],pose(r,q)))
    order=sorted(nodes,key=lambda r:len(nodes[r]))
    edges={}
    stats=[]
    for a,b in combinations(order,2):
        valid=set()
        for i,x in enumerate(nodes[a]):
            for j,y in enumerate(nodes[b]):
                gap=distance(x[3],y[3])
                if not isfinite(gap):
                    raise ValueError('Nonfinite pair clearance')
                if gap>=margin:
                    valid.add((i,j))
        edges[a,b]=valid
        stats.append(dict(pair=[a,b],compatible=len(valid),total=len(nodes[a])*len(nodes[b])))
    selected={}
    count=0
    def visit(index,left,right,width):
        nonlocal count
        if index==len(order):
            count+=1
            yield left+right,-width,tuple(selected.values()),left
            return
        r=order[index]
        for i,(t,d,_,_) in enumerate(nodes[r]):
            if all((j,i) in edges[k,r] for k,j in selected.items()):
                selected[r]=i
                yield from visit(index+1,max(left,t),max(right,paths[r]['time_s'][-1]-t),min(width,d))
                del selected[r]
    targets=[]
    def priority(item):
        span,neg_width,indices,_=item
        return (neg_width,span,indices) if prioritize_overlap else (span,neg_width,indices)
    for span,neg_width,indices,t in nsmallest(limit,visit(0,0.,0.,float('inf')),key=priority):
        chosen={r:nodes[r][i] for r,i in zip(order,indices)}
        targets.append(dict(span_s=span,overlap_s=-neg_width,centre_s=t,
            tasks={r:x[2] for r,x in chosen.items()},starts={r:t-x[0] for r,x in chosen.items()}))
    return dict(pairs=stats,compatible_groups=count,targets=targets)


def trace_at_rail(path, event, arm, anchor, static_ok, duration):
    """Continue a relocated centre in both directions, without moving the target.

    Return a candidate glue segment only. Adjacent transfers, interpolation
    against the source and the entire shared clock still require review.
    """
    _check_clock(path)
    if event['phase']!='glue' or event not in path['events']:
        raise ValueError('Select one continuous dispensing interval')
    t=path['time_s']
    start,end=event['start'],event['end']
    mid=(start+end)/2
    times=sorted({mid,*(v for v in t if start<=v<=end)})
    k=times.index(mid)
    points=[None]*len(times)
    bounds=np.asarray(arm.axis_bounds)
    rail=anchor[0]
    if not arm.rail_bounds[0]<=rail<=arm.rail_bounds[1]:
        return dict(reason='rail',time_s=mid)
    for i in [*range(k,len(times)),*range(k-1,-1,-1)]:
        at=times[i]
        j=bisect_right(t,at)-1
        q=np.asarray(path['q7'][j],float)
        if t[j]!=at:
            q=q+(path['q7'][j+1]-q)*((at-t[j])/(t[j+1]-t[j]))
        x,u,_=arm.process_point(q)
        seed=anchor if i==k else points[i-1 if i>k else i+1]
        answer=arm.solve(x,u,rail,seed,position_tol_m=.0001,angle_tol_deg=.1)
        if answer is None:
            return dict(reason='ik',time_s=at)
        y=np.asarray(answer[0],float)
        if not np.isfinite(y).all() or np.any(y<bounds[:,0]) or np.any(y>bounds[:,1]):
            return dict(reason='limits',time_s=at)
        if not static_ok(y):
            return dict(reason='static',time_s=at)
        points[i]=y
    clock=[0.]
    for a,b in zip(points,points[1:]):
        dt=duration(a,b)
        if not isfinite(dt) or dt<=0:
            return dict(reason='timing')
        clock.append(clock[-1]+dt)
    return dict(reason=None,time_s=clock,q7=[y.tolist() for y in points],
                events=[dict(event,start=0.,end=clock[-1])])
