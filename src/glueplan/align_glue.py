"""Align active dispensing intervals by relocating stationary time."""
import numpy as np
from .fleet_repair import check_peers, _sample_peers
from .insertions import _check_clock


def intersections(paths):
    from collections import Counter
    changes=Counter()
    for p in paths.values():
        for e in p['events']:
            if e['phase']=='glue':
                changes[e['start']]+=1
                changes[e['end']]-=1
    active=0
    previous=0.
    for t,n in sorted(changes.items()):
        if active==len(paths) and t>previous:
            yield previous,t
        active+=n
        previous=t


def alternatives(paths):
    span=max(p['time_s'][-1] for p in paths.values())
    for r,p in paths.items():
        slots=list(intersections({k:v for k,v in paths.items() if k!=r}))
        if not slots:
            continue
        holds=[i for i,e in enumerate(p['events']) if e['phase']=='wait']
        events=p['events']
        for i in holds:
            start=events[i]['end']
            low=events[i]['start']-start+.002
            if low>0:
                continue
            for j in [k for k in holds if k>i]+[len(events)]:
                tail=j==len(events)
                high=span-p['time_s'][-1] if tail else events[j]['end']-events[j]['start']-.002
                if high<0:
                    continue
                glue=[(e['start'],e['end']) for e in events[i+1:j] if e['phase']=='glue']
                if not glue:
                    continue
                def measure(dt):
                    return sum(max(0.,min(b+dt,y)-max(a+dt,x)) for a,b in glue for x,y in slots)
                baseline=measure(0.)
                # Overlap is piecewise linear, with extrema at aligned endpoints.
                shifts={max(low,min(high,t-u)) for a,b in glue for x,y in slots
                        for t,u in ((x,a),(y,b),((x+y)/2,(a+b)/2))}
                for dt in shifts:
                    gain=measure(dt)-baseline
                    if gain>1e-6:
                        yield dict(robot=r,left=i,right=j,shift_s=dt,gain_s=gain)


def shifted(p,change):
    i,j=change['left'],change['right']
    events=p['events']
    dt=change['shift_s']
    t=p['time_s']
    for e in events[i:i+1]+events[j:j+1]:
        a,b=t.index(e['start']),t.index(e['end'])
        if e['phase']!='wait' or any(not np.array_equal(q,p['q7'][a]) for q in p['q7'][a:b+1]):
            raise ValueError('Only stationary waits can be redistributed')
    start=events[i]['end']
    end=events[j]['start'] if j<len(events) else t[-1]
    def move(u):
        return u+dt if start<=u<=end else u
    out=dict(p,time_s=[move(u) for u in t],
             events=[dict(e,start=move(e['start']),end=move(e['end'])) for e in events])
    _check_clock(out)
    return out


def align(paths,pose,distance,*,predict=None,limit=8,progress=None):
    ordered=sorted(alternatives(paths),key=lambda x:(-x['gain_s'],abs(x['shift_s'])))
    candidates=[]
    for c in ordered:
        r=c['robot']
        if any(r==s['robot'] and abs(c['shift_s']-s['shift_s'])<.05 and
               (c['left'],c['right'])==(s['left'],s['right']) for s,_ in candidates):
            continue
        p=shifted(paths[r],c)
        test={**paths,r:p}
        core=[(x+y)/2 for x,y in intersections(test)
              if p['events'][c['left']]['end']<=x and y<=p['events'][c['right']-1]['end']]
        if not core:
            continue
        verdict=_sample_peers(test,pose,distance,.007,core)
        if not verdict['passed']:
            if progress:
                progress(dict(c,stage='glue_conflict',passed=False,conflict=verdict['pair'],time=verdict['time_s']))
            continue
        risks=[]
        if predict:
            for a,b in intersections(test):
                if p['events'][c['left']]['end']<=a and b<=p['events'][c['right']-1]['end']:
                    for k in paths:
                        if k!=r:
                            risk=predict(test,(r,k),(a+b)/2)
                            if risk is not None:
                                risks.append(risk)
        c['risk']=max(risks,default=None)
        candidates.append((c,test))
        if len(candidates)>=limit:
            break
    def rank(item):
        c=item[0]
        return c['gain_s']*(1-(c['risk'] or 0.))
    def variants():
        from .window_schedule import hold_at_node
        for c,test in sorted(candidates,key=rank,reverse=True):
            yield c,test
            r=c['robot']
            p=paths[r]
            early=c['shift_s']<0
            # Move the wait boundary towards the relevant glue event.
            # No timing change outside this block.
            a=p['events'][c['left']]['end']
            b=p['events'][c['right']-1]['end']
            q=test[r]
            for e in q['events'][c['left']+1:c['right']]:
                if e['phase']!='glue' or not any(x<e['end'] and y>e['start'] for x,y in intersections(test)):
                    continue
                t=(e['end'] if early else e['start'])-c['shift_s']
                times=p['time_s']
                nodes=[j for j,u in enumerate(times) if (t-1e-8<=u<b if early else a<u<=t+1e-8)
                    and not any(g['phase']=='glue' and g['start']<u<g['end'] for g in p['events'])]
                if not nodes:continue
                for j in sorted(set(np.asarray(nodes)[np.linspace(0,len(nodes)-1,min(len(nodes),6),dtype=int)])):
                    if not 0<j<len(times)-1:continue
                    if early:
                        adjusted=shifted(p,dict(c,right=len(p['events'])))
                        adjusted=hold_at_node(adjusted,int(j),-c['shift_s'])
                    else:
                        if c['right']!=len(p['events']):continue
                        adjusted=hold_at_node(p,int(j),c['shift_s'])
                    trial={**paths,r:adjusted}
                    gain=sum(y-x for x,y in intersections(trial))-start_overlap
                    if gain>1e-6 and adjusted['time_s'][-1]<=span+1e-8:
                        yield dict(c,node=int(j),gain_s=gain),trial
                break
    start_overlap=sum(y-x for x,y in intersections(paths))
    span=max(p['time_s'][-1] for p in paths.values())
    for c,test in variants():
        r=c['robot']
        p=test[r]
        a=paths[r]['events'][c['left']]['start']
        b=p['time_s'][-1]
        # A cheap veto only; never publish a result based on this screen.
        core=[(x+y)/2 for x,y in intersections(test)]
        screen=_sample_peers(test,pose,distance,.007,core)
        if screen['passed']:
            screen=_sample_peers(test,pose,distance,.007,np.arange(a,b,.2))
        report=check_peers(test,pose,distance) if screen['passed'] else screen
        if progress:
            progress(dict(c,passed=report['passed'],conflict=report.get('pair'),time=report.get('time_s')))
        if report['passed']:
            return dict(paths=test,report=report,alignment=c)
    return None
