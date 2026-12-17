"""Align intact dispensing blocks by reallocating stationary time.

With other robots fixed, concurrence changes slope only where valve edges
coincide. Search these offsets and the feasible time bounds, then probe the
changed arm against its peers. The final schedule requires a full review.
"""
from collections import defaultdict
from itertools import groupby
import numpy as np
from .fleet_repair import _sample_peers, _grid, check_peers
from .fleet_export import execution_summary
from .insertions import _check_clock


def _active(paths):
    changes=defaultdict(int)
    for p in paths.values():
        for e in p['events']:
            if e['phase']=='glue':
                changes[e['start']]+=1
                changes[e['end']]-=1
    count=0
    for t,k in sorted(changes.items()):
        if count==len(paths):
            yield last,t
        count+=k
        last=t


def _gains(strokes,spans,lower,upper,extra):
    # Integrate the piecewise linear overlap of two interval lists.
    slope=defaultdict(int)
    for s,t in strokes:
        for u,v in spans:
            if s+lower<=v and t+upper>=u:
                slope[u-t]+=1
                slope[u-s]-=1
                slope[v-t]-=1
                slope[v-s]+=1
    values={}
    total=rate=last=0.
    for x in sorted(set(slope)|{0.,lower,upper,*extra}):
        total+=rate*(x-last)
        if lower<=x<=upper:
            values[x]=total
        rate+=slope[x]
        last=x
    for x,y in values.items():
        if abs(x)>1.e-7:
            yield x,y-values[0.]


def _free_waits(p):
    times=p['time_s']
    waits=[]
    for e in p['events']:
        if e['phase']!='wait' or e.get('task') is not None:
            continue
        i,j=[times.index(e[k]) for k in ('start','end')]
        if any(tuple(q)!=tuple(p['q7'][i]) for q in p['q7'][i:j+1]):
            raise ValueError('Wait contains motion')
        waits.append((e['start'],e['end']))
    return waits


def _options(paths,r):
    p=paths[r]
    others={k:v for k,v in paths.items() if k!=r}
    spans=list(_active(others))
    times=p['time_s']
    peer_end=max(x['time_s'][-1] for x in others.values())
    horizon=max(peer_end,times[-1])
    waits=_free_waits(p)
    for l,(a,b) in enumerate(waits):
        for c,d in waits[l+1:]+[(times[-1],None)]:
            if b>=c:
                continue
            strokes=[(e['start'],e['end']) for e in p['events']
                     if e['phase']=='glue' and b<=e['start'] and e['end']<=c]
            lo=min(0.,a+.001-b)
            hi=horizon-c if d is None else max(0.,d-c-.001)
            if hi-lo<1.e-7:
                continue
            extra=(peer_end-c,lo*.75,lo*.5,lo*.25) if d is None else ()
            for delta,gain in _gains(strokes,spans,lo,hi,extra):
                saved=horizon-max(peer_end,c+delta) if d is None else 0.
                if gain>=-1.e-8 and (gain>1.e-6 or saved>1.e-6):
                    yield dict(arm=r,bounds=(a,b,c,d),offset=delta,saved=saved,gain=gain)


def _change(p,move):
    a,b,c,d=move['bounds']
    x=move['offset']
    def time(t):
        if t<=a or (d is not None and t>=d):
            return t
        if t<b:
            return t+x*((t-a)/(b-a))
        if t<=c:
            return t+x
        return t+x*((d-t)/(d-c))
    out=dict(p,time_s=[time(t) for t in p['time_s']],
             events=[dict(e,start=time(e['start']),end=time(e['end'])) for e in p['events']])
    _check_clock(out)
    return out


def _priority(m):
    return -round(m['saved'],7),-round(m['gain'],7)


def _fronts(offers):
    """Compare local overlap maxima across different movable time spans first."""
    sites=defaultdict(list)
    for m in offers:
        sites[m['arm'],m['bounds'],m['offset']>0,m['saved']>1.e-7].append(m)
    frontier=[]
    later=[]
    for group in sites.values():
        group.sort(key=lambda m:m['offset'])
        peaks=[]
        for i,m in enumerate(group):
            key=_priority(m)
            if ((i==0 or key<_priority(group[i-1])) and
                    (i==len(group)-1 or key<=_priority(group[i+1]))):
                peaks.append(m)
            else:
                later.append(m)
        peaks.sort(key=lambda m:(_priority(m),abs(m['offset'])))
        frontier.append(peaks)
    # Prefer one peak per distinct stopped interval before adjacent shifts.
    # Retain all other breakpoints as a fallback.
    for i in range(max(map(len,frontier),default=0)):
        yield sorted((row[i] for row in frontier if i<len(row)),
                     key=lambda m:(_priority(m),abs(m['offset'])))
    if later:
        yield sorted(later,key=lambda m:(_priority(m),abs(m['offset'])))

def _proposals(paths,forecast,conflicts,*,after_visit=False):
    offers=[m for r in paths for m in _options(paths,r)]
    if after_visit:
        layers=_fronts(offers)
        group_key=lambda m:_priority(m)[0]
    else:
        layers=[sorted(offers,key=lambda m:(_priority(m),abs(m['offset'])))]
        group_key=_priority
    for layer in layers:
        for _,group in groupby(layer,group_key):
            remaining=list(group)
            while remaining:
                chosen=remaining[0]
                r=chosen['arm']
                if after_visit:
                    # The forecast describes one encounter. Compare alternatives
                    # for that arm only, within the same cycle-time saving.
                    same=[m for m in remaining[:6] if m['arm']==r]
                    if forecast and r in conflicts and len(same)>1:
                        pair,t=conflicts[r]
                        def merit(m):
                            v=forecast({**paths,r:_change(paths[r],m)},pair,t)
                            return m['gain']*(1.-(v if v is not None else 0.))
                        chosen=max(same,key=merit)
                else:
                    def score(m):
                        arm=m['arm']
                        if forecast and arm in conflicts:
                            pair,t=conflicts[arm]
                            risk=forecast({**paths,arm:_change(paths[arm],m)},pair,t)
                            if risk is not None:return risk
                        return 1.
                    chosen=min(remaining[:6],key=score)
                remaining.remove(chosen)
                yield chosen


def _screen(test,m,pose,distance,conflicts):
    r=m['arm']
    a,b,c,d=m['bounds']
    stop=d if d is not None else max(c,test[r]['time_s'][-1])
    if r in conflicts:
        pair,t=conflicts[r]
        if a<=t<=stop:
            probe=_sample_peers({k:test[k] for k in pair},pose,distance,.007,[t])
            if not probe['passed']:
                return None
    # Include the stationary tail when the last motion was advanced.
    for dense in (False,True):
        grid=([v for v in _grid(test,.025) if a<=v<=stop] if dense
              else np.arange(a,stop,.125))
        for s in test:
            if s==r:
                continue
            proof=_sample_peers({r:test[r],s:test[s]},pose,distance,.007,grid,dense=dense)
            if not proof['passed']:
                conflicts[r]=(proof['pair'],proof['time_s'])
                return False
    return True


def align_reservations(fleet,pose,distance,*,limit,forecast=None,progress=None,after_visit=False):
    paths=fleet['paths']
    if limit<=0 or len(paths)<2 or fleet['pending'] or not fleet['report']['passed']:
        return fleet
    trials=probes=0
    moves=[]
    while trials<limit:
        conflicts={}
        for m in _proposals(paths,forecast,conflicts,after_visit=after_visit):
            r=m['arm']
            probes+=1
            test={**paths,r:_change(paths[r],m)}
            clear=_screen(test,m,pose,distance,conflicts)
            if clear is None and probes<limit*12:
                continue
            trials+=1
            if clear:
                paths=test
                moves.append(m)
                if progress:
                    progress(dict(stage='fleet_reservation',robot_id=r,trial=trials,
                                  message=f'{r} 调整关胶等待，复核多机共同时间表'))
                break
            if trials>=limit:
                break
        else:
            break
    if not moves:
        return fleet
    proof=check_peers(paths,pose,distance,step=.005)
    if not proof['passed']:
        return fleet
    summary=execution_summary(paths)
    if after_visit:
        note=fleet['visit_order']
        metrics=summary['execution_metrics']
        current=metrics['simultaneous_all_s']
        if proof['makespan_s']>fleet['report']['makespan_s']+1.e-8 or current<note['full_s']-1.e-8:
            return fleet
        offsets={r:next((e['start'] for e in p['events'] if e['phase']!='wait'),
                        p['time_s'][-1]) for r,p in paths.items()}
        detail=dict(note,initial_offsets_s=note['starts_s'],starts_s=offsets,
                    after_exchange_s=fleet['report']['makespan_s'],after_exchange_full_s=note['full_s'],
                    wait_moves=moves,wait_trials=trials,saved_s=note['previous_s']-proof['makespan_s'],
                    full_s=current)
        return dict(fleet,paths=paths,report=proof,visit_order=detail,**summary)
    return dict(fleet,paths=paths,report=proof,reservation_moves=moves,**summary)


def _wait_in_run(waits, *, before):
    """Use the largest adjustable part of one uninterrupted stop.

    Keep individual event boundaries. Short adjacent holds such as a
    controller settling interval must not hide a larger idle interval.
    """
    it = reversed(waits) if before else iter(waits)
    first = prev = next(it)
    for w in it:
        if (w[1] != prev[0] if before else w[0] != prev[1]):
            break
        if w[1]-w[0] > first[1]-first[0]:
            first = w
        prev = w
    return first


def _margin_shifts(paths, pair, when):
    """Borrow idle time across the closest approach without moving a process point."""
    horizon=max(p['time_s'][-1] for p in paths.values())
    for r in pair:
        path=paths[r]
        end=path['time_s'][-1]
        if when>=end:
            continue
        waits=_free_waits(path)
        prior=[w for w in waits if w[1]<=when and w[1]-w[0]>.001]
        later=[w for w in waits if w[0]>=when and w[1]-w[0]>.001]
        if not prior:
            continue
        a,b=_wait_in_run(prior,before=True)
        c,d=_wait_in_run(later,before=False) if later else (end,None)
        if b>=c:
            continue
        # In a terminal block the arm may use parked time up to the fleet
        # horizon. Never postpone the last finisher or prolong the cycle.
        lo=a+.001-b
        hi=horizon-c if d is None else d-c-.001
        others={k:p for k,p in paths.items() if k!=r}
        spans=list(_active(others))
        jobs=[(e['start'],e['end']) for e in path['events']
              if e['phase']=='glue' and b<=e['start'] and e['end']<=c]
        # Resolve small timing differences first. Also include the valve
        # breakpoints and feasible bounds of the actual free intervals.
        grid=[sign*.025*2**k for sign in (-1,1) for k in range(7)]
        for delta,gain in _gains(jobs,spans,lo,hi,grid):
            if gain>=-1.e-9:
                yield dict(arm=r,bounds=(a,b,c,d),offset=delta,gain=gain)


def _local_proposals(paths,pair,when,floor,pose,distance,forecast,limit):
    options=sorted(_margin_shifts(paths,pair,when),key=lambda m:abs(m['offset']))
    ranked=[]
    for m in options[:4*limit]:
        r=m['arm']
        p=_change(paths[r],m)
        trial={k:p if k==r else paths[k] for k in pair}
        # Check both the old instant and where that pose moved to.
        marks=(when,when+m['offset'])
        site=_sample_peers(trial,pose,distance,floor,marks)
        if not site['passed']:
            continue
        test={**paths,r:p}
        risk=forecast(test,pair,when) if forecast else None
        m['forecast']=None if risk is None else float(risk)
        m['probe_m']=site['checks'][0]['minimum_m']
        ranked.append(m)
    return sorted(ranked,key=lambda m:(
        -round(m['gain'],7),m['forecast'] if m['forecast'] is not None else 1.,
        -m['probe_m'],abs(m['offset'])))


def widen_clearance(fleet,pose,distance,*,limit,forecast=None,progress=None):
    """Improve the limiting pair without extending the clock or sacrificing concurrency."""
    from .launch_alignment import overlap
    paths=fleet['paths']
    report=fleet['report']
    if limit<=0 or fleet.get('pending') or len(paths)<2 or not report['passed'] or not report.get('checks'):
        return fleet
    worst=min(report['checks'],key=lambda item:item['minimum_m'])
    pair=worst['pair']
    old=worst['minimum_m']
    if old<.007 or old>=.014:
        return fleet
    when=worst.get('minimum_at_s')
    if when is None:
        site=_sample_peers({r:paths[r] for r in pair},pose,distance,.007,_grid(paths,.005),dense=True)
        if not site['passed']:
            return fleet
        when=site['checks'][0]['minimum_at_s']
    floor=old+1.e-6
    total=max(p['time_s'][-1] for p in paths.values())
    initial=overlap(paths)[0]
    choices=_local_proposals(paths,pair,when,floor,pose,distance,forecast,limit)
    best=[]
    for n,m in enumerate(choices[:limit],1):
        r=m['arm']
        a,b,c,d=m['bounds']
        test={**paths,r:_change(paths[r],m)}
        if overlap(test)[0]+1.e-8<initial or max(p['time_s'][-1] for p in test.values())>total+1.e-9:
            continue
        stop=total if d is None else d
        window=np.arange(a,stop,.025)
        interactions=[]
        for s in [*pair,*[k for k in paths if k not in pair]]:
            if s==r:
                continue
            probe=_sample_peers({r:test[r],s:test[s]},pose,distance,floor,window,dense=True)
            if not probe['passed']:
                break
            interactions.append(probe['checks'][0]['minimum_m'])
        else:
            best.append(dict(m,rank=n,screen_m=min(interactions)))
    for m in sorted(best,key=lambda x:(-x['screen_m'],-round(x['gain'],7),abs(x['offset']))):
        r=m['arm']
        test={**paths,r:_change(paths[r],m)}
        if progress:
            progress(dict(stage='fleet_reservation',robot_id=r,trial=m['rank'],
                          message='复核调整等待时长后的整车最小净距'))
        proof=check_peers(test,pose,distance,margin=floor,step=.005)
        if proof['passed']:
            updated=min(c['minimum_m'] for c in proof['checks'])
            note=dict(m,pair=pair,time_s=when,before_m=old,after_m=updated,
                      options=len(choices),checked=min(len(choices),limit))
            return dict(fleet,paths=test,report=proof,clearance_move=note,**execution_summary(test))
    return fleet


def _start_groups(ends, room):
    """Group robots sharing a critical end time or an available start delay."""
    late=max(ends,key=ends.get)
    if late not in room:
        return
    for k in room:
        yield frozenset(r for r in room if ends[r]>=ends[k])
        if room[k]<=room[late]:
            yield frozenset(r for r in room if room[r]>=room[k])
        if k!=late:
            yield frozenset((late,k))


def _start_offsets(paths):
    ends={r:p['time_s'][-1] for r,p in paths.items()}
    horizon=max(ends.values())
    waits={r:_free_waits(p) for r,p in paths.items()}
    room={r:w[0][1]-.005 for r,w in waits.items()
          if w and w[0][0]==0. and w[0][1]>.005}
    for group in dict.fromkeys(_start_groups(ends,room)):
        if len(group)<2:
            continue
        peers={r:p for r,p in paths.items() if r not in group}
        last=max((ends[r] for r in peers),default=0.)
        if last>=horizon:
            continue
        cap=min(room[r] for r in group)
        ids=tuple(r for r in paths if r in group)
        if not peers:
            yield dict(arms=ids,offset=-cap,saved=cap,gain=0.)
            continue
        moving=list(_active({r:paths[r] for r in ids}))
        fixed=list(_active(peers))
        extra=(last-horizon,-cap/2,-cap/4,-3*cap/4)
        prev=None
        for shift,gain in _gains(moving,fixed,-cap,0.,extra):
            # Include a crossing between valve edges where the original
            # overlap becomes attainable. The earliest acceptable shift
            # need not coincide with either endpoint of a dispensing event.
            if prev and prev[1]<-1.e-8 and gain>1.e-8:
                x=prev[0]-prev[1]*(shift-prev[0])/(gain-prev[1])
                yield dict(arms=ids,offset=x,saved=min(-x,horizon-last),gain=0.)
            if gain>=-1.e-8:
                yield dict(arms=ids,offset=shift,saved=min(-shift,horizon-last),gain=gain)
            prev=shift,gain


def _conflict_repeats(paths,move,witnesses,pose,distance):
    from .shift_forecast import command_at
    for a,b,x,y in reversed(witnesses):
        da=move['offset'] if a in move['arms'] else 0.
        db=move['offset'] if b in move['arms'] else 0.
        if da==db:
            continue
        # Preserve either arm's position at the previous encounter and
        # interpolate the other arm at the new relative time.
        for t in (x+da,y+db):
            if t<0. or t>max(paths[a]['time_s'][-1]+da,paths[b]['time_s'][-1]+db):
                continue
            pa=pose(a,command_at(paths[a],t-da)['q7'])
            pb=pose(b,command_at(paths[b],t-db)['q7'])
            if distance(pa,pb)<.007:
                return True
    return False


def advance_shared_wait(fleet,pose,distance,*,limit,progress=None):
    """Shorten launch waits jointly. All interior timings remain unchanged."""
    from .launch_alignment import overlap
    paths=fleet['paths']
    if limit<=0 or len(paths)<2 or fleet.get('pending') or not fleet['report']['passed']:
        return fleet
    before=overlap(paths)[0]
    offers=sorted(_start_offsets(paths),key=lambda m:(_priority(m),abs(m['offset'])))
    common=next((m for m in offers if len(m['arms'])==len(paths)),None)
    witnesses=[]
    trials=0
    for n,m in enumerate(offers,1):
        if m is not common and trials>=limit-int(common is not None):
            continue
        if _conflict_repeats(paths,m,witnesses,pose,distance):
            continue
        test=dict(paths)
        for r in m['arms']:
            p=paths[r]
            test[r]=_change(p,dict(bounds=(0.,p['events'][0]['end'],p['time_s'][-1],None),
                                   offset=m['offset']))
        if overlap(test)[0]<before-1.e-8:
            continue
        trials+=1
        stop=max(p['time_s'][-1] for p in test.values())
        proof=None
        if m is not common:
            proof=_sample_peers(test,pose,distance,.007,np.arange(0.,stop,.15),dense=True)
        if proof is None or proof['passed']:
            proof=check_peers(test,pose,distance,step=.005)
        if proof['passed']:
            row=dict(**m,screened=n,trials=trials)
            if progress:
                progress(dict(stage='fleet_reservation',trial=trials,robots=list(m['arms']),
                              message='共同提前起动，已复核全部机械臂的时序与净距'))
            return dict(fleet,paths=test,report=proof,shared_release=row,**execution_summary(test))
        a,b=proof['pair']
        t=proof['time_s']
        witnesses.append((a,b,t-(m['offset'] if a in m['arms'] else 0.),
                               t-(m['offset'] if b in m['arms'] else 0.)))
    return fleet
