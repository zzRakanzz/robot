"""Residual entry proposals for one in-memory GluePlan job.

Callbacks use metres, radians and seconds. No cross-job cache or task labels.
Only a full SDK geometry, speed and common-clock review may accept a proposal.
"""
from collections import defaultdict
from heapq import heappush, heappop
from itertools import product
import numpy as np
from .access_proposals import access_candidates
from .route_recovery import probe_entry,recover_trip
from .opening_modes import dry_indices
from .rail_seeds import follow_target
from scipy.spatial import cKDTree

def close_seeds(fleet,curves,arms,allowed,speeds):
    origins={}
    for r,p in fleet.items():
        ids=dry_indices(p)
        if not len(ids):continue
        for (rr,t),a in arms.items():
            if r!=rr:continue
            xyz=[a.process_point(p['q7'][i])[0] for i in ids]
            origins[r,t]=(ids,cKDTree(xyz))
    for k,curve in curves.items():
        for (r,t),(ids,tree) in origins.items():
            if r not in allowed[k]:continue
            d,nn=tree.query(curve)
            for goal in np.argsort(d):
                if d[goal]>.19:break
                index=int(ids[nn[goal]])
                anchor=fleet[r]['q7'][index]
                q=follow_target(arms[r,t],np.asarray(anchor),curve[goal])
                if q is None:continue
                dur=float(np.max(abs(q-anchor)/speeds))
                yield k,dict(robot=r,tool=t,index=index,goal=int(goal),q=q.tolist(),approach_bound_s=dur)

def pools(fleet,curves,arms,allowed,speeds):
    rows=defaultdict(list)
    for k,b in close_seeds(fleet,curves,arms,allowed,speeds):rows[k].append(b)
    for k,options in access_candidates(fleet,curves,arms,speeds,limit=12,retain_distant=True,allowed_owners=allowed):
        rows[k].extend(options)
    for k,opts in rows.items():
        taken=[]
        for seed in sorted(opts,key=lambda s:s['approach_bound_s']):
            if any(seed['robot']==v['robot']and seed['tool']==v['tool'] and seed['goal']==v['goal'] and
                   np.linalg.norm(np.subtract(seed['q'],v['q']))<.08 for v in taken):continue
            taken.append(seed)
        rows[k]=taken
    return rows

def local_trip(path, task, curve, arm, anchor, seed, clearance, duration):
    """Try reaching the far end in small steps if a direct projection failed.

    clearance and duration are for this arm and outlet. The caller must schedule
    a static_pass result with schedule_trip before updating current().
    """
    idx=next((int(i) for i in dry_indices(path)
              if np.array_equal(path['q7'][i],anchor)),None)
    if idx is None:return dict(stage='no_air_anchor')
    seed=dict(seed,index=idx)
    hit=probe_entry(path,arm,curve,seed,clearance)
    if hit['stage']=='blocked' and hit['fraction']==1.:
        return hit
    indirect=hit['stage']=='blocked'
    return recover_trip(task,curve,path,arm,seed,clearance,duration,
                        anchors=3 if indirect else 1,staged_anchors=2 if indirect else 0,
                        clearance_cap=getattr(clearance,'upper_bound_m',np.inf))


def progress_bridge(start, goal, rates, clearance, *, budget=128, margin=.001, bins=6):
    """Return proposal waypoints excluding both ends, or None when no proposal survived."""
    a,b,v=map(lambda x: np.asarray(x,float),(start,goal,rates))
    if any(x.shape!=(7,) or not np.isfinite(x).all() for x in (a,b,v)) or min(v)<=0 or bins<2:
        raise ValueError("Expected a rail and six joints with positive speeds")
    group=np.array([0,1,1,1,2,2,2])
    moving=[i for i in range(3) if np.any(a[group==i]!=b[group==i])]
    if not moving:return None
    groups=np.asarray(moving)
    costs=np.array([max(abs((b-a)/v)[group==i]) for i in moving])
    zero=(0,)*len(moving)
    end=(bins,)*len(moving)
    seen={}
    def ok(x):
        key=tuple(x)
        if key not in seen:
            if len(seen)>=budget:return False
            seen[key]=bool(clearance(x)>=margin)
        return seen[key]
    def clear(x,y):
        return all(ok(x+u*(y-x)) for u in (.5,.25,.75))
    if not ok(a) or not ok(b):return None
    if all(ok(a+u*(b-a)) for u in (.5,.25,.75,.125,.375,.625,.875)):return []
    if len(moving)<2:return None
    def state(p):
        alpha=np.zeros(3)
        alpha[groups]=np.array(p)/bins
        return np.where(alpha[group]==1.,b,a+alpha[group]*(b-a))
    # Search on the complete progress lattice. Reject only failed vertices
    # and edges. Delay exact geometry queries until a path is found.
    moves=[np.array(u)for u in product([0,1],repeat=len(groups))if any(u)]
    blocked=set()
    cuts=set()
    def find():
        queue=[(max(costs),0.,zero,None)]
        passed={}
        while queue:
            _,dist,p,prev=heappop(queue)
            if p in passed:continue
            passed[p]=prev
            if p==end:
                path=[p]
                while p!=zero:
                    p=passed[p]
                    path.append(p)
                return path[::-1]
            for move in moves:
                nxt=np.asarray(p)+move
                key=tuple(nxt)
                if max(nxt)>bins or key in passed or key in blocked or (p,key) in cuts:continue
                cost=dist+max(costs*move)/bins
                remaining=costs*(bins-nxt)/bins
                heappush(queue,(cost+max(remaining)+.12*sum(remaining),cost,key,p))
    while len(seen)<budget:
        path=find()
        if path is None:return None
        middle=sorted(range(1,len(path)-1),key=lambda i:abs(2*i+1-len(path)))
        bad=[path[i] for i in middle if not ok(state(path[i]))]
        if bad:
            blocked.update(bad)
            continue
        for u,v in zip(path,path[1:]):
            if not clear(state(u),state(v)):
                cuts.add((u,v))
                break
        else:return [state(p).tolist() for p in path[1:-1]]
    return None


def phase_trip(path,task,curve,robot,tool,process,arm,anchor,knot,speeds,clearance,duration,*,budget=108):
    """Try a disconnected, current-job bead from an allowed dry knot on the same arm."""
    if anchor not in dry_indices(path):return dict(stage='no_air_anchor')
    target=process['q7'][knot]
    calls=0
    def count(q):
        nonlocal calls
        calls+=1
        return clearance(q)
    via=progress_bridge(path['q7'][anchor],target,speeds,count,budget=budget)
    if via is None:return dict(stage='unlinked',phase_queries=calls)
    bridge=dict(index=anchor,u=process['source_u'][knot],via=via)
    seed=dict(robot=robot,tool=tool,bridges=[bridge])
    trial=recover_trip(task,curve,path,arm,seed,clearance,duration,
                        anchors=0,process_hint=process,
                        clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
    return dict(trial,phase_queries=calls)


def _phase_options(paths, pending, modes, speeds, allowed):
    """Order disjoint stroke-to-dry connections by a lower bound on travel time."""
    sources={}
    for mode in modes:
        task,r,t=mode['task_id'],mode['robot_id'],mode['tool_symbol']
        if task not in pending or r not in allowed[task] or r not in paths:continue
        if not mode['current_numeric_pass'] or not mode['body_self_verified']:continue
        if r not in sources:
            p=paths[r]
            ids=dry_indices(p)
            if not len(ids):continue
            q=np.asarray(p['q7'])[ids]
            sources[r]=q,cKDTree(q/speeds)
        q,tree=sources[r]
        process=mode['process']
        line=np.asarray(process['q7'])
        distances,indices=tree.query(line/speeds,p=np.inf)
        chosen=[]
        for j in np.argsort(distances):
            anchor=q[indices[j]]
            if any(np.linalg.norm((anchor-x)/speeds)<.025 and np.linalg.norm((line[j]-y)/speeds)<.025
                   for x,y in chosen):continue
            yield dict(task=task,robot=r,tool=t,anchor=anchor.tolist(),mode=mode['mode_id'],
                       knot=int(j),score=float(distances[j])+.15*len(chosen))
            chosen.append((anchor,line[j]))
            if len(chosen)==3:break


def residual_trials(current, pending, arms, allowed, speeds, modes, state, entry_left,
                    clearance, duration, limit, notify):
    """Resume only at a committed insertion. Keep the untried portion of each wave."""
    from hashlib import sha256
    speeds=np.asarray(speeds,float)
    remaining=state['queue']
    seen=set(state['seen'])
    hints={(m['task_id'],m['robot_id'],m['tool_symbol'],m['mode_id']):m['process'] for m in modes}
    while pending:
        if not remaining:
            if state['wave'] and state['count']==len(pending):
                if state['phases'] or not hints:break
                state['phases']=True
                options=_phase_options(current(),pending,modes,speeds,allowed)
                remaining.extend(sorted((p for p in options if entry_left[p['robot']]>0),
                                        key=lambda p:p['score'])[:limit])
            elif state['wave']<limit:
                paths=current()
                state['wave']+=1
                rows=pools(paths,{k:pending[k] for k in sorted(pending)},arms,allowed,speeds)
                for task,seeds in rows.items():
                    rank=0
                    for seed in seeds:
                        r,t=seed['robot'],seed['tool']
                        anchor=list(paths[r]['q7'][seed['index']])
                        token=sha256(repr((task,r,t,int(seed['goal']))).encode())
                        token.update(np.round(seed['q'],4).astype('<f8').tobytes())
                        token.update(np.asarray(anchor,'<f8').tobytes())
                        key=token.hexdigest()
                        if key in seen:continue
                        seen.add(key)
                        state['seen'].append(key)
                        remaining.append(dict(task=task,robot=r,tool=t,anchor=anchor,seed=seed,
                                              score=seed['approach_bound_s']+.08*rank))
                        rank+=1
                        if rank>=min(4,limit):break
                remaining.sort(key=lambda x:(x['score'],x['task']))
            else:break
            state['count']=len(pending)
            if not remaining:continue
        item=remaining.pop(0)
        task,r,t=item['task'],item['robot'],item['tool']
        if task not in pending or r not in allowed[task] or (r,t) not in arms:continue
        path=current()[r]
        phase='mode' in item
        info=dict(task=task,robot=r,tool=t,wave=state['wave'],
                  method='group_progress' if phase else 'local_continuation')
        if notify:notify(dict(info,stage='entry_probe'))
        def gap(x):return clearance(r,t,x)
        gap.upper_bound_m=getattr(clearance,'upper_bound_m',np.inf)
        def timing(x,y,on):return duration(r,t,x,y,on)
        if phase:
            if not entry_left[r]:continue
            index=next((int(i) for i in dry_indices(path)
                        if np.array_equal(path['q7'][i],item['anchor'])),None)
            if index is None:continue
            process=hints[task,r,t,item['mode']]
            trial=phase_trip(path,task,pending[task],r,t,process,arms[r,t],index,item['knot'],
                             speeds,gap,timing,budget=min(108,entry_left[r]))
            entry_left[r]-=trial['phase_queries']
            info.update(mode_id=item['mode'],phase_queries=trial['phase_queries'])
        else:
            trial=local_trip(path,task,pending[task],arms[r,t],item['anchor'],item['seed'],gap,timing)
            info['goal']=item['seed']['goal']
        yield info,trial
