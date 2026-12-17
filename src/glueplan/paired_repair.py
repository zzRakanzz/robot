"""Jointly phase two waiting arms against the remaining fleet's fixed clock."""
from bisect import bisect_right
from itertools import combinations
from functools import lru_cache
import numpy as np
from .paired_offsets import runs, movable, opportunities, shifts
from .launch_alignment import overlap
from .fleet_export import execution_summary
from .fleet_repair import check_peers, _sample_peers
from .reservation_blocks import _free_waits, _change


def _progress(blocks, offsets, clock, end):
    """Map proposed global times to local command times, including stops."""
    base=clock.copy()
    previous=np.zeros_like(clock)
    for i,(a,b,*_) in enumerate(blocks):
        delta=offsets[:,i]
        # A shifted boundary (e.g. .1 + .25) can round into the open wait
        # after subtraction. Clamp only the edge of the adjoining motion.
        base=np.where(clock<=a+previous,np.minimum(base,a),
                      np.where(clock<b+delta,a,np.maximum(clock-delta,b)))
        previous=delta
    return np.clip(base,0.,end)


def _when(blocks, offsets, t):
    """First occurrence of an original moving pose, or start of a hold."""
    times=np.full(len(offsets),t,dtype=float)
    for i,(a,b,*_) in enumerate(blocks):
        if t<=a:
            break
        if t<b:
            raise ValueError('Expected a motion time or left wait boundary')
        times=t+offsets[:,i]
    return times


def _probe(paths,pose,distance,margin):
    stop=max(p['time_s'][-1] for p in paths.values())
    for step in (.25,.05):
        review=_sample_peers(paths,pose,distance,margin,np.arange(0.,stop,step),dense=True)
        if not review['passed']:
            return review
    return check_peers(paths,pose,distance,margin=margin,step=.005)


def _search(paths, pair, candidates, pose, distance, margin, limit, forecast, progress):
    end={r:p['time_s'][-1] for r,p in paths.items()}
    cap=max(end.values())
    old=overlap(paths)[0]
    blocks={r:runs(paths[r],cap) if r in pair else [] for r in paths}
    offsets={r:np.asarray([z[pair.index(r)]for z,_ in candidates],float)
             if r in pair else np.empty((len(candidates),0)) for r in paths}
    ids=np.asarray([i for i,(_,score)in enumerate(candidates) if score>=old-.05],int)
    stats=dict(arms=pair,offered=len(ids),probes=0,filtered=0,screened=0,forecasts=0,
               changed=0,conflicts=[])

    @lru_cache(maxsize=8192)
    def at(r,t):
        ts=paths[r]['time_s'];q=paths[r]['q7']
        j=bisect_right(ts,t)
        if j==0 or j==len(ts):
            return pose(r,np.asarray(q[-1 if j else 0],float))
        u=np.asarray(q[j-1],float)
        return pose(r,u+(np.asarray(q[j])-u)*((t-ts[j-1])/(ts[j]-ts[j-1])))

    def reconsider(remaining,idx,contact):
        # At the same local pose on either arm, measure the other arm anew.
        # Candidates sharing a relative displacement often share the probe.
        pair0=contact['pair'];t=contact['time_s']
        for a,b in (pair0,pair0[::-1]):
            if not len(remaining):
                break
            u=float(_progress(blocks[a],offsets[a][idx:idx+1],np.array([t],float),end[a])[0])
            stamp=_when(blocks[a],offsets[a][remaining],u)
            times=_progress(blocks[b],offsets[b][remaining],stamp,end[b])
            group,inv=np.unique(times,return_inverse=True)
            ref=at(a,u)
            fail=np.asarray([distance(ref,at(b,k))<margin for k in group])
            stats['probes']+=len(group)
            remove=(stamp>=0.) & fail[inv]
            stats['filtered']+=int(remove.sum())
            remaining=remaining[~remove]
        return remaining

    def choose(remaining,hit):
        # Compare candidates with nearly equal common dispensing duration.
        first=remaining[0]
        if not forecast or hit is None or len(remaining)<2:
            return first
        scored=[]
        for k in remaining[:4]:
            z,w=candidates[k]
            if w<candidates[first][1]-.05:break
            prediction=forecast(shifts(paths,pair,z),hit['pair'],hit['time_s'])
            if prediction is None:
                return first
            stats['forecasts']+=1
            scored.append(((w-old)*(1.-prediction),-k))
        chosen=-max(scored)[1]
        stats['changed']+=int(chosen!=first)
        return chosen

    conflict=None
    while len(ids) and stats['screened']<limit:
        idx=int(choose(ids,conflict))
        ids=ids[ids!=idx]
        changes,_=candidates[idx]
        trial=shifts(paths,pair,changes)
        actual=overlap(trial)[0]
        if actual<=old+1.e-7 or max(p['time_s'][-1]for p in trial.values())>cap+1.e-8:
            continue
        stats['screened']+=1
        if progress and stats['screened']%8==1:
            progress(dict(stage='paired_wait',robots=list(pair),trials=stats['screened'],
                          remaining=len(ids),message='对照已发生的交会，调整两臂的关胶等待'))
        review=_probe(trial,pose,distance,margin)
        if review['passed']:
            stats.update(offsets_s=changes,before_s=old,after_s=actual)
            return trial,review,stats
        conflict=review
        ids=reconsider(ids,idx,review)
        stats['conflicts'].append(dict(pair=review['pair'],time_s=float(review['time_s']),
                                       gap_m=review['gap_m'],overlap_s=actual))
    return None,None,stats


def _early_finish(paths,pose,distance,margin,floor,limit):
    """Try earlier launches on the last arm, retaining the pre-search overlap."""
    ends={k:p['time_s'][-1] for k,p in paths.items()}
    r=max(ends,key=ends.get)
    slack=ends[r]-max(t for k,t in ends.items() if k!=r)
    waits=_free_waits(paths[r])
    if slack<=1.e-7 or not waits or waits[0][0]!=0.:
        return
    a,b=waits[0]
    cutoff=max(.001,b-slack)
    steps=np.unique(np.r_[cutoff,np.arange(np.ceil(cutoff/.05),np.ceil(b/.05))*.05])
    if len(steps)>limit:
        steps=steps[np.linspace(0,len(steps)-1,limit,dtype=int)]
    for start in steps:
        if start>=b-1.e-7:continue
        new=_change(paths[r],dict(bounds=(a,b,ends[r],None),offset=float(start-b)))
        trial={**paths,r:new}
        if overlap(trial)[0]<floor-1.e-7:continue
        report=_probe(trial,pose,distance,margin)
        if report['passed']:
            return trial,report,dict(robot=r,before_s=b,after_s=float(start))


def align_paired_waits(fleet,pose,distance,*,limit=32,margin=.007,forecast=None,progress=None):
    """Only advance the clock on a complete fleet after independent pair checks."""
    if limit<=0 or fleet.get('pending') or not fleet.get('report',{}).get('passed'):
        return fleet
    paths=fleet['paths']
    eligible=movable(paths)
    if len(eligible)<2:return fleet
    recorded=[]
    left=limit
    for pair in combinations(eligible,2):
        choices=opportunities(paths,pair)
        if not choices:continue
        updated,report,stats=_search(paths,pair,choices,pose,distance,margin,left,forecast,progress)
        recorded.append(stats)
        left-=stats['screened']
        if updated is not None:
            reduction=_early_finish(updated,pose,distance,margin,overlap(paths)[0],limit)
            if reduction:
                updated,report,stats['critical_launch']=reduction
            stats['final_s']=overlap(updated)[0]
            return dict(fleet,paths=updated,report=report,paired_waits=recorded,
                        **execution_summary(updated))
        if left<=0:break
    return dict(fleet,paired_waits=recorded)if recorded else fleet

