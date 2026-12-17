"""Pair progress on ordered motion samples. No collision freedom is inferred between samples."""
import numpy as np


def progress_corridor(clear, dispensing_a, dispensing_b):
    """Identify simultaneous processing states that admit both entry and exit.

    A diagonal advances both paths. Axis moves pause only a gun-off robot.
    Disconnected cells remain diagnostics for this sampling resolution.
    """
    clear=np.asarray(clear,dtype=bool)
    a,b=(np.asarray(v,dtype=bool) for v in (dispensing_a,dispensing_b))
    if a.ndim!=1 or b.ndim!=1 or not a.size or not b.size or clear.shape!=(a.size,b.size):
        raise ValueError('Pair matrix must match two nonempty motion clocks')
    def sweep(valid,x,y):
        seen=np.zeros_like(valid)
        for i,j in np.ndindex(valid.shape):
            if valid[i,j]:
                seen[i,j]=((i==0 and j==0) or (i>0 and j>0 and seen[i-1,j-1])
                           or (i>0 and not y[j] and seen[i-1,j])
                           or (j>0 and not x[i] and seen[i,j-1]))
        return seen
    inbound=sweep(clear,a,b)
    outbound=sweep(clear[::-1,::-1],a[::-1],b[::-1])[::-1,::-1]
    simultaneous=a[:,None]&b[None,:]
    connected=inbound&outbound
    return dict(connected=connected,inbound=inbound,outbound=outbound,
                simultaneous=simultaneous&connected,complete=bool(connected[-1,-1]))

def repair_frontier(clear, dispensing_a, dispensing_b, *, excluded=(), isolate_repairs=False,
                    include_clock=False):
    """Locate dry segments to change on a blocked pair clock.

    Lexicographically minimize samples with no movable arm, then all
    conflicting samples, then elapsed ticks. Exclude sample pairs where
    proposed dry changes failed body checks for this trial. Optionally require
    both arms to advance into and out of corrections so held poses stay fixed.
    Only hints for replanning.
    """
    valid=np.asarray(clear,dtype=bool)
    a,b=(np.asarray(s,dtype=bool) for s in (dispensing_a,dispensing_b))
    if a.ndim!=1 or b.ndim!=1 or not a.size or not b.size or valid.shape!=(a.size,b.size):
        raise ValueError('Pair samples and phase flags must agree')
    excluded=set(map(tuple,excluded))
    parent=np.zeros(valid.shape,dtype=np.uint8)
    scores={}
    for i,j in np.ndindex(valid.shape):
        if (i,j) in excluded:continue
        choices=[]
        if not i and not j:
            choices.append(((0,0,0),0))
        if i and j and (i-1,j-1) in scores:
            choices.append((scores[i-1,j-1],3))
        if (i and not b[j] and (i-1,j) in scores
                and (not isolate_repairs or valid[i,j] and valid[i-1,j])):
            choices.append((scores[i-1,j],1))
        if (j and not a[i] and (i,j-1) in scores
                and (not isolate_repairs or valid[i,j] and valid[i,j-1])):
            choices.append((scores[i,j-1],2))
        if not choices:continue
        (fixed,bad,ticks),move=min(choices,key=lambda x:x[0])
        parent[i,j]=move
        if not valid[i,j]:
            fixed+=int((a[i] or i in (0,len(a)-1)) and (b[j] or j in (0,len(b)-1)))
            bad+=1
        scores[i,j]=fixed,bad,ticks+1
    i,j=len(a)-1,len(b)-1
    if (i,j) not in scores:return None
    fixed,bad,ticks=scores[i,j]
    conflicts=[]
    clock=[]
    while True:
        if include_clock:clock.append((int(i),int(j)))
        if not valid[i,j]:
            free=[k for k,(s,n) in enumerate(((a,i),(b,j))) if not s[n] and 0<n<len(s)-1]
            conflicts.append(dict(samples=[i,j],movable=free))
        move=int(parent[i,j])
        if not move:break
        if move&1:i-=1
        if move&2:j-=1
    result=dict(fixed=fixed,conflicting=bad,ticks=ticks-1,conflicts=conflicts[::-1])
    if include_clock:result['clock']=clock[::-1]
    return result


def corrected_air(path, shifts, step_s):
    """Blend signed seven-axis offsets between dry samples, pinning process boundaries.

    Preserve all original command times. This produces a trial for subsequent
    checks of speeds, limits, static clearance and paired motion.
    """
    from .shift_forecast import command_at
    if not shifts:return path
    if not np.isfinite(step_s) or step_s<=0:raise ValueError('Invalid spacing')
    end=path['time_s'][-1]
    fixed={0.,end}
    for event in path['events']:
        if event['phase'] in ('glue','hold','wait'):
            fixed.update((event['start'],event['end']))
    offsets={t:np.zeros(7) for t in fixed}
    for index,delta in shifts.items():
        t=index*step_s
        if not 0<t<end or t in fixed or command_at(path,t)['phase'] in ('hold','process'):
            raise ValueError('Only interior dry poses may change')
        if np.shape(delta)!=(7,) or not np.isfinite(delta).all():
            raise ValueError('Expected finite seven-axis offsets')
        offsets[t]=np.asarray(delta,float)
    for index in shifts:
        for i in (index-1,index+1):
            offsets.setdefault(min(end,max(0.,i*step_s)),np.zeros(7))
    anchors=sorted(offsets)
    times=sorted(set(path['time_s'])|{t for t in anchors if t in fixed or
                                       command_at(path,t)['phase'] not in ('hold','process')})
    changes=np.column_stack([np.interp(times,anchors,col)for col in
                             np.array([offsets[t] for t in anchors]).T])
    original=dict(zip(path['time_s'],path['q7']))
    q=[(np.asarray(original[t] if t in original else command_at(path,t)['q7'])+d).tolist()
       for t,d in zip(times,changes)]
    return dict(path,time_s=times,q7=q)


def screen_air_changes(source,trial,speed_ok,clearance,*,margin=.001):
    """Screen local edits before pairing. Both paths retain the original clock.

    Return the first rejection, or None for a candidate requiring fleet checks.
    """
    from .shift_forecast import command_at
    if (trial['events']!=source['events'] or trial['time_s'][0]!=source['time_s'][0]
            or trial['time_s'][-1]!=source['time_s'][-1]
            or not set(source['time_s']).issubset(trial['time_s'])):
        raise ValueError('Screen edits before adding waits and retain source knots')
    times=trial['time_s']
    q=np.asarray(trial['q7'],float)
    if q.shape!=(len(times),7) or not np.isfinite(q).all() or not np.all(np.diff(times)>0):
        raise ValueError('Expected a finite seven-axis command sequence')
    changed=[not np.array_equal(x,command_at(source,t)['q7'])for t,x in zip(times,q)]
    edges=[]
    for i,(t,u) in enumerate(zip(times,times[1:])):
        if not (changed[i] or changed[i+1]):continue
        state=command_at(source,(t+u)/2)
        if state['phase'] in ('hold','process') or (i==0 and changed[0]) or (
                i==len(times)-2 and changed[-1]):
            return dict(reason='fixed',edge=i)
        x,y=q[i:i+2]
        if not speed_ok(state['tool'],x,y,u-t):return dict(reason='speed',edge=i)
        d=np.abs(y-x)
        n=max(2,int(np.ceil(max((u-t)/.025,d[0]/.004,d[1:].max()/.01))))
        edges.append((i,state['tool'],n))
    for i,tool,n in edges:
        for k in range(n+1):
            x=q[i]+(q[i+1]-q[i])*(k/n)
            if not clearance(tool,x)>=margin:
                return dict(reason='static',edge=i,time_s=times[i]+(times[i+1]-times[i])*k/n)
    return None


def apply_clock(path,indices,step_s):
    """Insert holds in a progress sequence without stretching the source motion.

    Beyond the last tick the shorter arm remains parked at its final pose.
    """
    from itertools import groupby
    from math import ceil
    from .window_schedule import delayed
    if not np.isfinite(step_s) or step_s<=0:raise ValueError('Invalid spacing')
    last=ceil(path['time_s'][-1]/step_s)
    groups=[(i,len(list(rows))-1)for i,rows in groupby(indices)]
    if [i for i,_ in groups]!=list(range(last+1)):
        raise ValueError('Progress must cover each source sample in order')
    for i,n in reversed(groups):
        if not n or i==last:continue
        if not i:
            path=delayed(path,n*step_s)
        else:
            path=_dry_hold(path,i*step_s,n*step_s)
            if path is None:raise ValueError('Cannot hold during dispensing')
    return path


def _dry_hold(path,time,seconds):
    """Split affine air motion at its interpolated pose, never a process stroke."""
    from bisect import bisect_left
    from .window_schedule import hold_at_node
    from .shift_forecast import command_at
    if seconds<=0:return path
    times=path['time_s']
    if not 0<time<times[-1]:return None
    j=bisect_left(times,time)
    state=command_at(path,time)
    if state['glue_on']:return None
    if times[j]!=time:
        path=dict(path,time_s=times[:j]+[time]+times[j:],
                  q7=path['q7'][:j]+[state['q7'].tolist()]+path['q7'][j:])
    return hold_at_node(path,j,seconds)


def sample_pair(paths,pair,pose,distance,*,step_s=1.,margin=.007):
    """Generate timing hints. This coarse grid never certifies a schedule."""
    from math import ceil
    from .shift_forecast import command_at
    from .window_schedule import _slice
    if not np.isfinite(step_s) or step_s<=0 or not np.isfinite(margin) or margin<0:
        raise ValueError('Invalid pair sampling limits')
    reduced={}
    samples=[]
    on=[]
    for r in pair:
        p=paths[r]
        first=p['events'][0]
        if first['phase']=='wait' and first['end']<p['time_s'][-1]:
            p=_slice(p,first['end'],p['time_s'][-1])
        reduced[r]=p
        states=[command_at(p,k*step_s) for k in range(ceil(p['time_s'][-1]/step_s)+1)]
        samples.append([pose(r,state['q7'])for state in states])
        on.append([state['glue_on']for state in states])
    # Keep the inner sweep within the station's pose cache even on long
    # chains. The column order and the two robot arguments stay unchanged.
    left,right=samples
    clear=np.empty((len(left),len(right)),dtype=bool)
    for j in range(0,len(right),256):
        block=right[j:j+256]
        for i,x in enumerate(left):
            clear[i,j:j+len(block)]=[distance(x,y)>=margin for y in block]
    return reduced,progress_corridor(clear,*on)


def _segment(mask,index):
    lo=hi=int(index)
    while lo and mask[lo-1]:lo-=1
    while hi+1<len(mask) and mask[hi+1]:hi+=1
    return lo,hi


def releases(matrix,i,j):
    """Find a lateral passage, followed by room for the first arm to leave."""
    lo,hi=_segment(matrix[:,j],i)
    _,stop=_segment(matrix[i,:],j)
    valid=np.flatnonzero(np.all(matrix[hi:,j:stop+1],axis=0))
    if not len(valid):return
    ext=j+int(valid[-1])
    exits=np.flatnonzero(np.all(matrix[hi:,ext:],axis=1))
    if not len(exits):return
    leave=hi+int(exits[0])
    for crossing in range(j+int(valid[0])+1,ext+1):
        if crossing<=j+2 or crossing>stop:continue
        yield lo,hi,crossing,leave

def conflicting_pair(paths, trials):
    """Prioritize nonoverlapping arms with a shared processing window elsewhere."""
    from collections import Counter
    from itertools import combinations
    from .align_glue import intersections
    if len(paths)<3 or next(intersections(paths),None) is not None:return None
    votes=Counter(frozenset(item['pair']) for item in trials if item.get('pair'))
    pairs=[]
    for a,b in combinations(paths,2):
        group={a:paths[a],b:paths[b]}
        if next(intersections(group),None) is not None:continue
        if not all(any(e['phase']=='glue' for e in p['events']) for p in group.values()):continue
        rest={r:p for r,p in paths.items() if r not in group}
        windows=list(intersections(rest))
        if not windows:continue
        gap=min(max(e['start']-f['end'],f['start']-e['end'])
                for e in paths[a]['events'] if e['phase']=='glue'
                for f in paths[b]['events'] if f['phase']=='glue')
        pairs.append((votes[frozenset(group)],gap,sum(y-x for x,y in windows),(a,b)))
    return max(pairs)[-1] if pairs else None


def coordinate_pair(paths,pair,pose,distance,*,step_s=1.,max_trials=200,forecast=None,progress=None):
    """Align two conflicting arms with the other arms' common processing windows."""
    from .align_glue import intersections
    from .launch_alignment import overlap
    from .fleet_launch import delayed
    from .fleet_repair import check_peers,_sample_peers
    others={r:p for r,p in paths.items() if r not in pair}
    windows=list(intersections(others))
    if not windows:return None
    p,grid=sample_pair(paths,pair,pose,distance,step_s=step_s)
    end=max(x['time_s'][-1]for x in paths.values())
    previous=overlap(paths)[0]
    misses=[]
    count=0
    for left,right in reversed(windows):
        t=(left+right)/2
        for flip in (False,True):
            a,b=pair[::-1] if flip else pair
            matrix=grid['connected'].T if flip else grid['connected']
            on=grid['simultaneous'].T if flip else grid['simultaneous']
            for i,j in np.argwhere(on)[::-1]:
                sa,sb=t-i*step_s,t-j*step_s
                if min(sa,sb)<0 or sb+p[b]['time_s'][-1]>end:continue
                head=paths[a]['time_s'][-1]-p[a]['time_s'][-1]
                for lo,hi,cross,leave in releases(matrix,i,j):
                    entry=(lo+.5)*step_s
                    release=(hi-.5)*step_s
                    if entry>=i*step_s or release<=i*step_s:continue
                    early=max(0.,sa-head)
                    pause=max(0.,(cross-j+i)*step_s-release)
                    later=max(0.,(leave-2)*step_s-release)
                    if max(sa+pause+p[a]['time_s'][-1],sb+later+p[b]['time_s'][-1])>end:continue
                    x=_dry_hold(p[a],release,pause)
                    if x is None:continue
                    x=_dry_hold(x,entry,early)
                    y=_dry_hold(p[b],(cross+2)*step_s,later)
                    if x is None or y is None:continue
                    trial={**others,a:delayed(x,sa-early),b:delayed(y,sb)}
                    common=overlap(trial)[0]
                    if common<=previous:continue
                    count+=1
                    if count>max_trials:return None
                    risk=forecast(trial,(a,b),t) if forecast else None
                    proof=_sample_peers(trial,pose,distance,.007,[t,*misses[-24:]])
                    if proof['passed']:
                        proof=_sample_peers(trial,pose,distance,.007,np.arange(0.,end,.25))
                    if proof['passed']:proof=check_peers(trial,pose,distance)
                    info=dict(pair=[a,b],time_s=t,trial=count,forecast=risk,passed=proof['passed'],
                              full_overlap_s=common,conflict=proof.get('pair'))
                    if progress:progress(info)
                    if proof['passed']:
                        return dict(paths=trial,report=proof,coordination=info)
                    if proof['time_s'] not in misses[-24:]:misses.append(proof['time_s'])
    return None
