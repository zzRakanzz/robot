"""Research moves for task order. Return unverified timing probes only."""
from collections import defaultdict
from itertools import combinations
from math import fsum
from shared_route_common_time import fingerprint
from sdk_slack_overlap import _intersect

def paths_of(c,r):
    return [op['incoming_air_path']for op in c['robot_chains'][r]]+[next(x['path'] for x in c['final_exits'] if x['robot_id']==r)]

def _tools(p):
    return p.get('tool_symbols') or [p['tool_symbol']]*len(p['q7'])

def circuits(c,r):
    # Reuse only a matching E1, six joints and selected nozzle. No connectors.
    paths=paths_of(c,r)
    touches=defaultdict(dict)
    for i,p in enumerate(paths):
        if not p or any(p['glue_on']):return []
        for k,(q,tool) in enumerate(zip(p['q7'],_tools(p))):
            touches[tuple(q),tool].setdefault(i,k)
    unique={}
    for key,row in touches.items():
        if len(row)<3:continue
        for a,b,d in combinations(row,3):
            cuts=tuple((i,row[i]) for i in (a,b,d))
            # Prefer an interior gate when a repeated endpoint would leave
            # no travel on one side for the splice diagnostics.
            key=(a,b,d)
            def interior(triple):
                return all(0<k<len(paths[i]['q7'])-1 for i,k in triple)
            if key not in unique or (not interior(unique[key]) and interior(cuts)):
                unique[key]=cuts
    return sorted(unique.values(),key=lambda x:-(x[2][0]-x[0][0]))

def _join(paths,i,j):
    a,u=i;b,v=j
    x=paths[a];y=paths[b]
    if x['q7'][u]!=y['q7'][v] or _tools(x)[u]!=_tools(y)[v]:
        raise ValueError('A gate must be a shared physical state')
    t0=x['time_s'][0];t1=x['time_s'][u]-t0
    ts=[t-t0 for t in x['time_s'][:u+1]]+[t1+(t-y['time_s'][v]) for t in y['time_s'][v+1:]]
    qs=x['q7'][:u+1]+y['q7'][v+1:]
    tools=_tools(x)[:u+1]+_tools(y)[v+1:]
    if any(l>=h for l,h in zip(ts,ts[1:])):raise ValueError('Time precision lost at gate')
    return dict(time_s=ts,q7=qs,tool_symbols=tools,tool_symbol=tools[-1],glue_on=[False]*len(ts),
                source_slices=[(a,0,u),(b,v,len(y['q7'])-1)],candidate_kind='closed_exchange_probe',
                joint_verified=False,accepted=False,body_self_verified=False)

def exchange(c,r,cuts):
    first,second,last=cuts
    i,j,k=(a for a,b in cuts)
    if not 0<=i<j<k<=len(c['robot_chains'][r]):raise ValueError('Invalid gate order')
    paths=paths_of(c,r)
    chain=c['robot_chains'][r]
    order=list(range(i))+list(range(j,k))+list(range(i,j))+list(range(k,len(chain)))
    changed={j:_join(paths,first,second),i:_join(paths,last,first),k:_join(paths,second,last)}
    new=[]
    for n,index in enumerate(order):
        row=chain[index]
        new.append(dict(row,order=n+1,incoming_air_path=changed.get(index,paths[index])))
    exits=[dict(x,task_id=new[-1]['task_id'],path=changed.get(len(chain),paths[-1]))if x['robot_id']==r else x for x in c['final_exits']]
    return dict(robot_chains=dict(c['robot_chains'],**{r:new}),final_exits=exits,
                run_id='exchange_probe_'+fingerprint([c['run_id'],r,cuts]),
                accepted=False,joint_verified=False,requires_new_assignment=True)


def order_candidates(components, pair, *, precedences=()):
    """Return whole closed excursions on either conflict side in alternating order.

    Only the off-gun splice points are matched. The candidate still needs
    static evidence, a new assignment identity and a full common clock.
    """
    a,b=pair
    if a==b:raise ValueError('A conflict requires two different arms')
    menus={r:circuits(components,r)for r in pair}
    for i in range(max(map(len,menus.values()))):
        for r in pair:
            if i>=len(menus[r]):continue
            cuts=menus[r][i]
            candidate=exchange(components,r,cuts)
            positions={op['task_id']:j for j,op in enumerate(candidate['robot_chains'][r])}
            if any(x in positions and y in positions and positions[x]>=positions[y]
                   for x,y in precedences):continue
            yield dict(robot_id=r,cuts=cuts,components=candidate)


def align_pair(spans, ends, pair, offset, *, completion_bound_s, minimum_overlap_s):
    """Translate two starts together while preserving the other reservations.

    spans and ends include all existing execution waits on the other arms.
    Pair times are local to their starts, offset = start[b] minus start[a].
    The intersection length is piecewise linear in their joint translation.
    Test all breakpoints, including the two ends of its legal domain.
    """
    a,b=pair
    lo=max(0.,offset)
    hi=completion_bound_s-max(ends[a]-offset,ends[b])
    fixed=[r for r in spans if r not in pair]
    if hi<lo or any(ends[r]>completion_bound_s for r in fixed):return []
    paired=_intersect([(l-offset,h-offset) for l,h in spans[a]],spans[b])
    if not paired:return []
    common=[(0.,completion_bound_s)]
    for r in fixed:common=_intersect(common,spans[r])
    points={lo,hi}
    for first in common:
        for second in paired:
            points.update(t-u for t in first for u in second if lo<=t-u<=hi)
    proposals=[]
    for start in sorted(points):
        windows=_intersect([(l+start,h+start) for l,h in paired],common)
        overlap=fsum(h-l for l,h in windows)
        if overlap+1.e-9<minimum_overlap_s:continue
        shifts={a:start-offset,b:start}
        proposals.append(dict(pair_start_delays_s=shifts,processing_windows_s=windows,
            predicted_all_robot_processing_s=overlap,accepted=False,joint_verified=False,
            predicted_Cmax_s=max(ends[r]+shifts.get(r,0.)for r in spans)))
    return sorted(proposals,key=lambda p:(p['predicted_Cmax_s'],-p['predicted_all_robot_processing_s']))

