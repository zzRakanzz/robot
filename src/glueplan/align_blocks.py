"""Redistribute initial idle time while protecting downstream reservations."""
from math import ceil
from itertools import product
from functools import reduce
from operator import and_
from .insertions import _check_clock
from .fleet_repair import check_peers, _sample_peers


def overlap(paths):
    changes={}
    for p in paths.values():
        for e in p['events']:
            if e['phase']=='glue':
                for key,sign in [('start',1),('end',-1)]:
                    changes[e[key]]=changes.get(e[key],0)+sign
    active=0
    total=prev=0.
    for t in sorted(changes):
        if active==len(paths):total+=t-prev
        prev=t
        active+=changes[t]
    return total


def advance_block(p,delta):
    """Move the first block earlier. Recover its clock at a stop or home."""
    events=p['events']
    if delta==0:return p
    if delta<0 or events[0]['phase']!='wait' or delta>=events[0]['end']:
        raise ValueError('Outside available initial wait')
    t,q=p['time_s'],p['q7']
    start=t.index(events[0]['end'])
    if any(x!=q[0] for x in q[:start+1]):raise ValueError('Moving wait')
    for i,e in enumerate(events[1:],1):
        if e['phase']=='wait' and i>1:
            end=t.index(e['end'])
            if any(x!=q[end] for x in q[t.index(e['start']):end]):
                raise ValueError('Moving wait')
            tm=[0.]+[v-delta for v in t[start:t.index(e['start'])+1]]+t[end:]
            states=[q[0]]+q[start:t.index(e['start'])+1]+q[end:]
            suffix=[dict(e,start=e['start']-delta)]+events[i+1:]
            break
        if e['phase']=='exit' and q[t.index(e['end'])]==q[0]:
            end=t.index(e['end'])
            tm=[0.]+[v-delta for v in t[start:end+1]]+t[end:]
            states=[q[0]]+q[start:end+1]+q[end:]
            suffix=[dict(e,start=e['end']-delta,phase='wait',task=None)]+events[i+1:]
            i+=1
            break
    else:return None
    seq=[dict(events[0],end=events[0]['end']-delta)]
    seq.extend(dict(e,start=e['start']-delta,end=e['end']-delta)for e in events[1:i])
    new=dict(p,time_s=tm,q7=states,events=seq+suffix)
    _check_clock(new)
    return new


def defer_prefix(p,seconds,duration):
    """Start later and regain the original clock during the return to standby."""
    _check_clock(p)
    t,q,events=p['time_s'],p['q7'],p['events']
    if events[0]['phase']!='wait' or seconds<0:return None
    if not seconds:return p
    index={v:i for i,v in enumerate(t)}
    start=index[events[0]['end']]
    if any(v!=q[0] for v in q[:start+1]):raise ValueError('Moving wait')
    end=next((k for k,e in enumerate(events) if e['phase']=='exit' and q[index[e['end']]]==q[0]),None)
    if end is None:return None
    first=max((k for k in range(end) if events[k]['phase']=='glue'),default=-1)+1
    if not first:return None
    tm=t.copy()
    for j in range(1,start+1):
        tm[j]=t[j]*(1+seconds/t[start])
    slack=seconds
    for k in range(1,end+1):
        e=events[k]
        for i in range(index[e['start']],index[e['end']]):
            if k>=first and e['phase'] in ('exit','air'):
                old=t[i+1]-t[i]
                dt=duration(e['tool'],q[i],q[i+1],old)
                if not 0<dt<=old:raise ValueError('Invalid duration')
                slack=max(0.,slack-(old-dt))
            tm[i+1]=t[i+1]+slack
    if slack>1e-9:return None
    seq=[dict(e,start=tm[index[e['start']]],end=tm[index[e['end']]])for e in events]
    result=dict(p,time_s=tm,events=seq)
    _check_clock(result)
    return result


def delay_tail(p,delta,after):
    """Delay the final block at a stationary wait or an idle return pose."""
    if not delta:return p
    for i in range(len(p['events'])-2,-1,-1):
        e=p['events'][i]
        if e['end']<after:break
        if e['phase']=='wait':
            from .fleet_repair import _extend_pause
            return _extend_pause(p,i,delta)
        if e['phase']!='exit':continue
        when=e['end']
        j=p['time_s'].index(when)
        if p['q7'][j]!=p['q7'][0]:continue
        tm=p['time_s'][:j+1]+[v+delta for v in p['time_s'][j:]]
        q=p['q7'][:j+1]+p['q7'][j:]
        seq=p['events'][:i+1]+[dict(e,start=when,end=when+delta,phase='wait',task=None)]
        seq.extend(dict(v,start=v['start']+delta,end=v['end']+delta) for v in p['events'][i+1:])
        out=dict(p,time_s=tm,q7=q,events=seq)
        _check_clock(out)
        return out
    return None


def proposals(paths,tick=1.,resolution=.05,cap=400000,tail_after=None):
    """Use bit masks for ranking only. Each returned overlap is exact."""
    if tick<=0 or resolution<=0:raise ValueError('Invalid resolution')
    options={}
    masks={}
    count=1
    end=max(p['time_s'][-1]for p in paths.values())
    for r,p in paths.items():
        _check_clock(p)
        high=p['events'][0]['end'] if p['events'][0]['phase']=='wait' else 0
        steps=max(1,ceil(high/tick))
        if tail_after is not None:steps=1+int((end-p['time_s'][-1])/tick)
        if steps*count>cap:raise ValueError('Increase shift step')
        options[r]={}
        for n in range(steps):
            test=advance_block(p,n*tick) if tail_after is None else delay_tail(p,n*tick,tail_after)
            if not test:break
            options[r][n]=test
            bits=0
            for e in test['events']:
                if e['phase']=='glue':
                    a,b=(round(e[k]/resolution) for k in ('start','end'))
                    bits|=((1<<(b-a))-1)<<a
            masks[r,n]=bits
        count*=len(options[r])
    ranking=[]
    base=overlap(paths)
    for choice in product(*options.values()):
        score=reduce(and_,(masks[item] for item in zip(paths,choice))).bit_count()
        if score*resolution>base:
            ranking.append((-score,sum(choice),choice))
    for _,__,choice in sorted(ranking):
        test={r:options[r][i]for r,i in zip(paths,choice)}
        score=overlap(test)
        if score>base+1e-6:
            yield score,dict(zip(paths,[n*tick for n in choice])),test


def align_blocks(paths,pose,distance,*,forecast=None,tick=1.,limit=80,progress=None,tail_after=None):
    """Prioritize overlap, use neural risk to rank near ties, then verify."""
    source=proposals(paths,tick,tail_after=tail_after)
    excluded=set()
    witnesses={}
    queue=[]
    def feasible(row):
        return not any((a,b,row[1][a],row[1][b]) in excluded for a,b in witnesses)
    for attempt in range(limit):
        queue=[row for row in queue if feasible(row)]
        while len(queue)<10:
            row=next(source,None)
            if row is None:break
            if feasible(row):queue.append(row)
        if not queue:return None
        best=max(row[0] for row in queue)
        def risk(row):
            if row[0]<best-.05:return (2.,0.)
            if not forecast or not witnesses:return (0.,-row[0])
            pair=next(reversed(witnesses))
            value=forecast(row[2],pair,witnesses[pair][-1])
            return (1. if value is None else value,-row[0])
        idx=min(range(len(queue)),key=lambda i:risk(queue[i]))
        score,delta,test=queue.pop(idx)
        report=None
        for pair,times in witnesses.items():
            report=_sample_peers({r:test[r] for r in pair},pose,distance,.007,times[-8:])
            if not report['passed']:break
        if not report or report['passed']:
            end=max(p['time_s'][-1]for p in test.values())
            report=_sample_peers(test,pose,distance,.007,(k*.5 for k in range(ceil(end*2))))
        if report['passed']:report=check_peers(test,pose,distance)
        if progress:progress(attempt,score,delta,report)
        if report['passed']:
            return dict(paths=test,report=report,overlap_s=score,
                        shifted_s={r:(-d if tail_after is None else d)for r,d in delta.items()},tried=attempt+1)
        a,b=report['pair']
        excluded.add((a,b,delta[a],delta[b]))
        witnesses.setdefault((a,b),[]).append(report['time_s'])
