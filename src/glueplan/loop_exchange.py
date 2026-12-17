"""Order alternatives from repeated arm states in a reviewed motion chain."""
from bisect import bisect_right
from dataclasses import dataclass
from heapq import heappush,heapreplace
from math import ceil,isfinite
from collections import defaultdict
from itertools import combinations
from .insertions import _check_clock
from .window_schedule import _join,_slice


def loop_exchanges(path):
    """Swap adjacent closed excursions without adding any geometric edge.

    Use only on order-free tasks before time reservations. The caller must
    check the complete fleet clock again. Preserve all directed glue moves.
    """
    _check_clock(path)
    t=path['time_s']
    es=path['events']
    if any(e['phase'] not in ('air','glue','exit') for e in es):
        return
    ends=[e['end']for e in es]
    glue_ends=[e['end']for e in es if e['phase']=='glue']
    visits=defaultdict(list)
    for i,q in enumerate(path['q7']):
        j=min(bisect_right(ends,t[i]),len(es)-1)
        e=es[j]
        if e['phase']=='glue' and e['start']<t[i]:continue
        if j and e['start']==t[i] and es[j-1]['tool']!=e['tool']:continue
        visits[tuple(q),e['tool']].append((i,bisect_right(glue_ends,t[i])))
    seen=set()
    for group in visits.values():
        for (i,u),(j,v),(k,w) in combinations(group,3):
            if not u<v<w or (u,v,w) in seen:continue
            seen.add((u,v,w))
            cuts={t[i],t[j],t[k]}
            events=[]
            for e in es:
                points=[e['start'],*sorted(z for z in cuts if e['start']<z<e['end']),e['end']]
                for a,b in zip(points,points[1:]):
                    events.append(dict(e,start=a,end=b))
            source=dict(path,events=events)
            parts=[_slice(source,a,b)for a,b in [(0.,t[i]),(t[j],t[k]),(t[i],t[j]),(t[k],t[-1])]if b>a]
            trial=_join(parts)
            final=next(e['task']for e in reversed(trial['events'])if e['phase']=='glue')
            target=None
            for e in reversed(trial['events']):
                if e['phase']=='glue':target=e['task']
                else:
                    e['phase']='exit' if target is None else 'air'
                    e['task']=final if target is None else target
            yield dict(path=trial,cuts=(i,j,k),blocks=(u,v,w))


def _closed_trips(path):
    """Partition a closed chain into trips returning to the same axes and dry links."""
    _check_clock(path)
    events=path['events']
    if (tuple(path['q7'][0])!=tuple(path['q7'][-1])
            or any(e['phase'] not in ('air','enter','glue','exit','wait') for e in events)):
        return []
    glue=[e for e in events if e['phase']=='glue']
    if len(glue)<2:return []
    begin=[e['start']for e in glue]
    end=[e['end']for e in glue]
    last={}
    interior={}
    spans=[]
    for i in range(len(path['q7'])-1,-1,-1):
        t=path['time_s'][i]
        done=bisect_right(end,t)
        if done<len(begin) and begin[done]<t:
            continue
        q=tuple(path['q7'][i])
        j,count=last.setdefault(q,(i,done))
        if done<len(glue):
            interior.setdefault(q,(i,done))
        if done==0 and count==len(glue):
            j,count=interior[q]
        if done<count:
            spans.append((i,j,done,count))
    # Cover all bead intervals with the fewest independently closed trips. A change of orientation is possible
    # only between disjoint trips, never through a bead.
    suffix=[()]*(len(glue)+1)
    for i,j,u,v in spans:
        rest=suffix[v]
        if v<len(glue) and (not rest or rest[0][0]<j):
            continue
        if not suffix[u] or len(rest)+1<len(suffix[u]):
            suffix[u]=((i,j),)+rest
    return list(suffix[0])

def _reverse_visits(path,blocks,speed_ok):
    """Reverse only dry links between closed trips. Preserve each internal clock."""
    if len(blocks)<2:return
    t=path['time_s']
    ends={t[i] for b in blocks for i in b}
    events=[]
    for e in path['events']:
        cuts=[e['start'],*sorted(u for u in ends if e['start']<u<e['end']),e['end']]
        if e['phase'] in ('wait','glue') and len(cuts)>2:return
        events.extend(dict(e,start=x,end=y)for x,y in zip(cuts,cuts[1:]))
    source=dict(path,events=events)
    parts=[]
    def dry(i,j):
        if i==j:return True
        part=_slice(source,t[i],t[j],reverse=True)
        k=0
        for e in part['events']:
            if e['phase'] not in ('air','enter','exit'):return False
            while part['time_s'][k]<e['end']:
                x,y=part['q7'][k:k+2]
                dt=part['time_s'][k+1]-part['time_s'][k]
                if not speed_ok(e['tool'],x,y,dt):return False
                k+=1
        for e in part['events']:
            e['phase']='reverse_air'
        parts.append(part)
        return True
    cursor=len(t)-1
    for a,b in reversed(blocks):
        if not dry(b,cursor):return
        parts.append(_slice(source,t[a],t[b]))
        cursor=a
    if not dry(0,cursor):return
    # Keep task and completion labels inside each intact trip. Only the
    # reversed connectors acquire a new destination or exit label.
    result=_join(parts)
    target=None
    tail=next(e['task']for e in reversed(result['events'])if e['phase']=='glue')
    for e in reversed(result['events']):
        if e['phase']=='glue':target=e['task']
        elif e['phase']=='reverse_air':
            e['phase']='exit' if target is None else 'air'
            e['task']=tail if target is None else target
    return result

def _swept_boxes(samples,bounds):
    """Enclose all mounted parts at each sampled pose, including parked ends."""
    if bounds is None:
        return None
    import numpy as np
    boxes=np.asarray([bounds(x) for x in samples],dtype=float)
    return boxes[:,0].min(axis=1),boxes[:,1].max(axis=1)


def _compatible_offsets(a,b,left,right,distance,box_a,box_b,conflicts=None):
    """Bit k+left marks a surviving relative launch offset of k ticks."""
    import numpy as np
    import math
    screen_gap=.007+2.e-6  # same rounding allowance as the geometry queries
    mask=0
    for k in range(-left,right+1):
        d=2*k
        start,stop=min(0,d),max(len(a),len(b)+d)
        times=range(start,stop)
        if box_a is not None and box_b is not None:
            # Clamp both tails. A robot awaiting launch or already at rest
            # can still interfere. Only discard strictly separated boxes.
            t=np.arange(start,stop)
            i=np.clip(t,0,len(a)-1)
            j=np.clip(t-d,0,len(b)-1)
            lo,hi=box_a
            lower,upper=box_b
            apart=np.any((lo[i]-upper[j]>screen_gap)|(lower[j]-hi[i]>screen_gap),axis=1)
            times=t[~apart]
        for tick in times:
            x=min(max(0,tick),len(a)-1)
            y=min(max(0,tick-d),len(b)-1)
            gap=distance(a[x],b[y])
            if not math.isfinite(gap):raise ValueError('Missing pair distance')
            if gap<.007:
                if conflicts is not None:
                    conflicts[k]=int(tick)
                break
        else:
            mask|=1<<(k+left)
    return mask



def moving_paths(paths):
    """Strip only discretionary stationary launch waits from each timeline."""
    from .launch_alignment import _launch_wait
    base={}
    for r,path in paths.items():
        p=_launch_wait(path)
        e=p['events'][0]
        if e['phase']=='wait' and e.get('task') is None and e['end']<p['time_s'][-1]:
            k=p['time_s'].index(e['end'])
            if any(tuple(q)!=tuple(p['q7'][0]) for q in p['q7'][1:k+1]):
                raise ValueError('Launch wait contains motion')
            p=_slice(p,e['end'],p['time_s'][-1])
        base[r]=p
    return base


def _joint_choices(arms,variants,step,room,relations,minimum,limit):
    # Retain independent single-arm challengers. Otherwise a long prefix of
    # compatible clocks for the first ordering can starve all later modes.
    eligible=[r for r in arms if len(variants[r])>1]
    seen=set()
    for leader in [None]+(eligible if len(eligible)>1 else []):
        width=limit if leader is None else max(1,limit//len(eligible))
        for row in _search_domain(arms,variants,step,room,relations,minimum,width,only=leader):
            signature=tuple(row[r] for r in arms)
            if signature not in seen:
                seen.add(signature)
                yield row


def _search_domain(arms,variants,step,room,relations,minimum,limit,only=None):
    # A launch choice is (whole-trip ordering, offset). Propagate only pair restrictions.
    clocks={}
    for r in arms:
        for index,path in enumerate(variants[r]):
            mask=0
            first=None
            for e in path['events']:
                if e['phase']=='glue':
                    if first is None:first=e['start']
                    lo,hi=[ceil(8*e[k]/step-.5) for k in ('start','end')]
                    mask|=(1<<hi)-(1<<lo)
            clocks[r,index]=mask,path['time_s'][-1],first or 0.
    domains={r:[(1<<(room[r]+1))-1]*len(variants[r]) for r in arms}
    if only is not None:
        for r,d in domains.items():
            for i in range(len(d)):
                if i!=int(r==only):d[i]=0
    # Sample the fast launch frontier and the simultaneous processing frontier independently.
    fronts=([],[])
    budget=limit*10000
    def visit(chosen,available,window,finish,latest):
        nonlocal budget
        r=arms[len(chosen)]
        options=0
        for x in available[r]:options|=x
        tail=arms[len(chosen)+1:]
        if not tail and all(t>0 for _,t in chosen):options&=1
        while options and budget:
            bit=options&-options
            options-=bit
            k=bit.bit_length()-1
            stop=max(finish,clocks[r,0][1]+step*k)
            if all(len(a)==limit and round(stop,8)>-a[0][0] for a in fronts):break
            for m,d in enumerate(available[r]):
                if not d&bit:continue
                budget-=1
                if budget<=0:return
                mask,_,first=clocks[r,m]
                joint=window & (mask<<(8*k))
                gain=joint.bit_count()*step/8
                if gain+step<minimum:continue
                times=chosen+((m,k),)
                start=max(latest,first+step*k)
                if tail:
                    allowed={}
                    for peer in tail:
                        ways=[x & (relations[r,m,peer,n]>>(room[r]-k)) for n,x in enumerate(available[peer])]
                        if not any(ways):break
                        allowed[peer]=ways
                    else:
                        visit(times,allowed,joint,stop,start)
                    if not budget:return
                else:
                    for a,key in zip(fronts,((gain,-start),(-start,gain))):
                        offer=(-round(stop,8),*key,times)
                        if len(a)<limit:heappush(a,offer)
                        elif offer>a[0]:heapreplace(a,offer)
    visit((),domains,-1,0.,0.)
    found=set()
    for front in fronts:
        for row in sorted(front,reverse=True):
            times=row[-1]
            if times in found:continue
            found.add(times)
            yield {r:(i,k*step) for r,(i,k)in zip(arms,times)}

@dataclass
class _Launch:
    end: float
    full: float
    pair_overlap: float
    starts: dict
    paths: dict
    blocks: dict
    encounters: tuple

    def priority(self):
        return round(self.end,8), -self.full, -self.pair_overlap, max(self.starts.values())

    def lag(self,pair):
        a,b=pair
        return (pair,a in self.blocks,b in self.blocks,round(self.starts[b]-self.starts[a],9))


def launch_choices(paths,alternatives,step,horizon,old_full,keep,screen_pose,
                   screen_distance,screen_bounds):
    """Joint domains for visit order and relative launch on a common clock.

    The two states of an arm share their duration. A rejected offset excludes
    only that pair of visit orders, never the whole timing alternative.
    """
    import numpy as np
    from .fleet_repair import _dense_positions
    from .launch_alignment import overlap
    arms=sorted(paths,key=lambda r:-paths[r]['time_s'][-1])
    room={r:int((horizon-paths[r]['time_s'][-1])/step) for r in arms}
    if min(room.values())<0:return lambda rejected: ()
    variants={r:[paths[r]] for r in arms}
    for r,(q,_) in alternatives.items():
        if abs(paths[r]['time_s'][-1]-q['time_s'][-1])>1.e-7:
            raise ValueError('Visit exchange changed the motion duration')
        variants[r].append(q)
    positions={}
    boxes={}
    for r in arms:
        for i,path in enumerate(variants[r]):
            times=np.arange(0.,path['time_s'][-1],step/2)
            samples=[screen_pose(r,q) for _,(q,) in _dense_positions({r:path},times)]
            samples.append(screen_pose(r,path['q7'][-1]))
            positions[r,i]=samples
            boxes[r,i]=_swept_boxes(samples,screen_bounds)
    relations={}
    witnesses={}
    for r,s in combinations(arms,2):
        for i in range(len(variants[r])):
            for j in range(len(variants[s])):
                key=r,i,s,j
                failed={}
                relations[key]=_compatible_offsets(positions[r,i],positions[s,j],room[r],room[s],
                                                   screen_distance,boxes[r,i],boxes[s,j],failed)
                witnesses[key]=failed
    del positions,boxes
    def search(rejected):
        # Re-open the start domain after a whole shortlist is eliminated.
        # The ordering of arm ids in a contact report may differ from the
        # duration order used by the domain. Preserve the sign of the lag.
        available=relations.copy()
        for (a,b),i,j,delay in rejected:
            if (a,i,b,j) not in available:
                a,b,i,j,delay=b,a,j,i,-delay
            available[a,i,b,j]&=~(1<<(room[a]+round(delay/step)))
        for option in _joint_choices(arms,variants,step,room,available,old_full,keep):
            times={r:t for r,(_,t) in option.items()}
            chosen={r:variants[r][i] for r,(i,_) in option.items()}
            blocks={r:alternatives[r][1] for r,(i,_) in option.items() if i}
            events={r:dict(events=[dict(e,start=e['start']+times[r],end=e['end']+times[r])
                                   for e in p['events'] if e['phase']=='glue'])for r,p in chosen.items()}
            full,pairs=overlap(events)
            if full<old_full:continue
            end=max(p['time_s'][-1]+times[r] for r,p in chosen.items())
            # Adjacent rejected starts identify the time windows worth forecasting.
            near=[]
            for r,s in combinations(arms,2):
                i,a=option[r]
                j,b=option[s]
                lag=round((b-a)/step)
                failed=witnesses[r,i,s,j]
                for k in (lag-1,lag+1):
                    if k in failed:
                        when=a+failed[k]*step/2
                        if 0.<=when<=end:
                            near.append(((r,s),when))
            yield _Launch(end,full,pairs,times,chosen,blocks,tuple(near))
    return search


def _choose_launch(options,materialize,forecast,witnesses,old_full):
    """Order equal-cycle offers by their predicted retained overlap gain."""
    options.sort(key=_Launch.priority)
    first=options[0]
    if forecast is None:return first,0
    tied=[v for v in options[:6] if round(v.end,8)==round(first.end,8)]
    if len(tied)<2:return first,0
    calls=0
    def value(c):
        nonlocal calls
        encounters=list(c.encounters)
        for pair,signature,local in witnesses:
            if signature==c.lag(pair)[1:3]:
                encounters.append((pair,local+c.starts[pair[0]]))
        risk=0.
        if encounters:
            test=materialize(c)
            for pair,t in dict.fromkeys(encounters):
                if not 0.<=t<=c.end:continue
                v=forecast(test,pair,t)
                if v is None:continue
                calls+=1
                if not isfinite(v) or not 0<=v<=1:raise ValueError('Invalid time risk')
                risk=max(v,risk)
        return (c.full-old_full)*(1.-risk)
    result=max(tied,key=value)
    return result,calls


def reserve_choices(fleet,search,pose,distance,old_end,old_full,step,limit,forecast,progress):
    """Qualify relative starts and refine the resulting wait intervals."""
    import numpy as np
    from .fleet_launch import delayed
    from .fleet_repair import check_peers,_sample_peers
    from .fleet_export import execution_summary
    rejected=set()
    witnesses=[]
    trials=forecasts=reranked=0
    def materialize(c):
        return {r:delayed(p,c.starts[r]) for r,p in c.paths.items()}
    candidates=list(search(rejected))
    refinements=0
    while trials<limit:
        candidates=[c for c in candidates if not any(c.lag(pair) in rejected for pair,_,_ in witnesses)]
        if not candidates:
            if not rejected:break
            refinements+=1
            candidates=list(search(rejected))
            if not candidates:break
        first,calls=_choose_launch(candidates,materialize,forecast,witnesses,old_full)
        forecasts+=calls
        reranked+=int(first is not candidates[0])
        candidates.remove(first)
        trials+=1
        test=materialize(first)
        report=_sample_peers(test,pose,distance,.007,np.arange(0.,first.end,.05),dense=True)
        if report['passed']:
            if progress:
                progress(dict(stage='fleet_visit_check',trial=trials,robots=list(first.blocks),
                              message='按共同时间表复核全部指令和机间净距'))
            report=check_peers(test,pose,distance,step=.005)
        if report['passed']:
            note=dict(robots=list(first.blocks),blocks=first.blocks,starts_s=first.starts,trials=trials,
                      previous_s=old_end,saved_s=old_end-report['makespan_s'],
                      previous_full_s=old_full,full_s=first.full,step_s=step,
                      boundary_predictions=forecasts,reranked_trials=reranked,
                      domain_refinements=refinements)
            from .reservation_blocks import align_reservations
            changed=dict(fleet,paths=test,report=report,visit_order=note,**execution_summary(test))
            return align_reservations(changed,pose,distance,limit=min(limit,12),
                                      forecast=forecast,progress=progress,after_visit=True)
        pair=tuple(report['pair'])
        failed=first.lag(pair)
        rejected.add(failed)
        witnesses.append((pair,failed[1:3],report['time_s']-first.starts[pair[0]]))
    return fleet


def reorder_and_reserve(fleet,pose,distance,*,speed_ok,screen_pose,screen_distance,
                        limit,progress=None,forecast=None,screen_bounds=None):
    """Reduce critical launch waits without changing bead geometry or rail travel.

    Applicable to independent tasks and one rigid tool assembly per robot.
    The final check includes all command times, the holds and the parked arms.
    """
    from .launch_alignment import overlap
    if limit<=0 or fleet.get('pending') or not fleet['report']['passed'] or len(fleet['paths'])<2:
        return fleet
    paths=fleet['paths']
    old_end=max(p['time_s'][-1] for p in paths.values())
    old_full=overlap(paths)[0]
    base=moving_paths(paths)
    lower=max(p['time_s'][-1] for p in base.values())
    # Look for savings of at least half the gap to the longest moving chain.
    horizon=(lower+old_end)/2
    step=max(.5,horizon/640)
    if horizon-lower<step:return fleet
    alternatives={}
    limit=min(64,limit)
    for r in base:
        blocks=_closed_trips(base[r])
        if len(blocks)<2:continue
        new=_reverse_visits(base[r],blocks,lambda *args:speed_ok(r,*args))
        if not new:continue
        alternatives[r]=(new,blocks)
        if progress:
            progress(dict(stage='fleet_visit_order',robot_id=r,blocks=len(blocks),
                          message='联合选择各臂的任务组顺序和启动时刻'))
    search=launch_choices(base,alternatives,step,horizon,old_full,limit*4,
                                   screen_pose,screen_distance,screen_bounds)
    return reserve_choices(fleet,search,pose,distance,old_end,old_full,step,limit,forecast,progress)
