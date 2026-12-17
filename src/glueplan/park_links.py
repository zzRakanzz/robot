"""Replace a dry round trip through park by a fully checked connection."""
import numpy as np
from .insertions import _check_clock


def park_links(paths, *, after=0.):
    for robot,p in paths.items():
        times=p['time_s']
        q=np.asarray(p['q7'])
        home=np.flatnonzero(np.all(q==q[0],axis=1))
        for idx,e in enumerate(p['events']):
            if e['phase'] not in ('air','exit','enter') or e['end']<=after:
                continue
            a,b=[times.index(e[x]) for x in ('start','end')]
            for k in home[(home>a)&(home<b)]:
                # Retain the departure and approach. Prefer endpoints that
                # return to the same region of joint space across park.
                # A finely sampled withdrawal may put both process endpoints
                # outside the local park neighbourhood. Keep them in the search.
                for i in dict.fromkeys([a,*range(max(a,k-8),k)]):
                    if times[i]<after:continue
                    for j in dict.fromkeys([b,*range(k+1,min(k+10,b+1))]):
                        span=times[j]-times[i]
                        travel=abs(np.diff(q[i:j+1,0])).sum()-abs(q[i,0]-q[j,0])
                        if travel<.001:continue
                        d=abs(q[j]-q[i])
                        similarity=np.linalg.norm(d*np.array([1.5,1.,1.,1.,.45,.55,.35]))
                        yield dict(robot=robot,event=idx,i=i,j=j,park=int(k),
                                   saved_m=float(travel),score=float(span/(1+similarity)))


def port_return_links(robot,path,arms):
    """A port selection at park can hide a single dry round trip."""
    events=path['events']
    t=path['time_s']
    q=np.asarray(path['q7'])
    travel=np.r_[0.,np.abs(np.diff(q[:,0])).cumsum()]
    for idx,(left,right) in enumerate(zip(events,events[1:])):
        if left['phase']!='air' or right['phase']!='air' or left['task']!=right['task']:continue
        u,v=left['tool'],right['tool']
        if u==v or not np.array_equal(arms[robot,u].mount,arms[robot,v].mount):continue
        k=t.index(left['end'])
        if not np.array_equal(q[k],q[0]):continue
        lo,hi=t.index(left['start']),t.index(right['end'])
        def nodes(a,b):
            # Sample by elapsed time so slow folds are represented even
            # when the dispensing neighbourhood is much more densely sampled.
            times=np.linspace(t[a],t[b],min(b-a+1,16))
            cut=np.searchsorted(t,times)
            return np.unique(np.clip(np.r_[cut,cut-1,a,b],a,b))
        for i in nodes(lo,k-1):
            for j in nodes(k+1,hi):
                saved=travel[j]-travel[i]-abs(q[i,0]-q[j,0])
                if saved<.001:continue
                gap=np.linalg.norm((q[i]-q[j])*[1.5,1,1,1,.45,.55,.35])
                yield dict(robot=robot,event=idx,i=int(i),j=int(j),park=k,
                           saved_m=float(saved),score=float((t[j]-t[i])/(1+gap)))


def compact_port_returns(fleet,arms,duration,clearance,pose,distance,*,limit=32,progress=None):
    """Keep dispensing and the physical tool fixed. Move the dry outlet switch."""
    from .fleet_repair import check_peers,_sample_peers
    from .launch_alignment import overlap
    paths=fleet['paths']
    if not fleet['report']['passed'] or fleet.get('pending') or limit<=0:return fleet
    r=max(paths,key=lambda k:paths[k]['time_s'][-1])
    p=paths[r]
    t=p['time_s']
    end=t[-1]
    before=overlap(paths)[0]
    options=[]
    seen={}
    def priority(x):
        local=x['park']-x['i']<=6 and x['j']-x['park']<=3
        return not local,-x['score']
    for item in sorted(port_return_links(r,p,arms),key=priority):
        ends=np.asarray([p['q7'][item['i']],p['q7'][item['j']]])
        group=seen.setdefault(item['park'],[])
        if any(np.max(abs(ends-x))<.18 for x in group):continue
        group.append(ends)
        options.append(item)
        if len(options)>=limit:break
    for rank,link in enumerate(options[:limit]):
        a,i,j=link['event'],link['i'],link['j']
        old,new=p['events'][a:a+2]
        events=p['events'][:a]+[dict(old,end=t[j])]
        if new['end']>t[j]:events.append(dict(new,start=t[j]))
        events.extend(p['events'][a+2:])
        # Only the replacement edge uses the preceding outlet. Leave all
        # retained edges on their original outlet and at their original speed.
        span=t[j]-t[i]
        x,y=np.asarray(p['q7'][i]),np.asarray(p['q7'][j])
        if any(not clearance(r,old['tool'],x+f*(y-x))>=.001 for f in (.5,.25,.75)):continue
        trial=shortcut(dict(p,events=events),link,
            lambda tool,x,y:duration(r,tool,x,y,span),lambda tool,x:clearance(r,tool,x))
        if not trial:continue
        short=trial.pop('path')
        if progress:progress(dict(stage='fleet_port_return',robot_id=r,task_id=old['task'],candidate_number=rank+1))
        from .window_schedule import hold_at_node
        for fraction in (0.,.25,.5,.75,.875,.95):
            delay=fraction*trial['saved_s']
            if delay and i+1>=len(short['time_s'])-1:break
            candidate={**paths,r:hold_at_node(short,i+1,delay) if delay else short}
            if max(x['time_s'][-1] for x in candidate.values())>=end-1e-7:continue
            if overlap(candidate)[0]+1e-8<before:continue
            if not _sample_peers(candidate,pose,distance,.007,np.arange(t[i],end,.2))['passed']:continue
            report=check_peers(candidate,pose,distance,step=.025)
            if report['passed']:
                return dict(fleet,paths=candidate,report=report,port_return=dict(
                    trial,task=old['task'],attempts=rank+1,hold_s=delay,net_saved_s=end-report['makespan_s']))
            if report['time_s']<=short['time_s'][i+1]:break
    return fleet


def detour_links(robot,path,*,per_event=5):
    """Find two close seven-axis states bracketing a rail reversal within one valve-off event."""
    times=path['time_s']
    q=np.asarray(path['q7'])
    travel=np.r_[0.,np.cumsum(np.abs(np.diff(q[:,0])))]
    events=[]
    for index,e in enumerate(path['events']):
        if e['phase'] not in ('air','enter','exit'):continue
        a,b=[times.index(e[k]) for k in ('start','end')]
        excess=travel[b]-travel[a]-abs(q[b,0]-q[a,0])
        if excess<.001:continue
        # Sample uniformly in time as well as in command order. Long edges can
        # be represented by only two commands among hundreds of tiny steps.
        n=min(64,b-a+1)
        grid=np.linspace(times[a],times[b],n)
        order=np.searchsorted(times[a:b+1],grid)+a
        nodes=np.unique(np.r_[np.linspace(a,b,n,dtype=int),order,np.maximum(order-1,a)])
        left,right=np.triu_indices(len(nodes),1)
        i,j=nodes[left],nodes[right]
        saved=travel[j]-travel[i]-abs(q[j,0]-q[i,0])
        span=np.asarray(times)[j]-np.asarray(times)[i]
        keep=np.flatnonzero((saved>=max(.001,.25*excess))&(j>i+1))
        if not len(keep):continue
        d=np.linalg.norm((q[j]-q[i])*[1.5,1,1,1,.45,.55,.35],axis=1)
        score=span*saved/(.15+d)
        # At a turn a pair of safe clearance poses can bracket a long return
        # even when the closest states in joint space cut through the body.
        turns=np.flatnonzero(np.diff(np.sign(np.diff(q[a:b+1,0])))!=0)+a+1
        pivots=[]
        for u in turns:
            for v in (u-1,u+1):
                if a<=v<=b and abs(q[u,0]-q[v,0])>=.1*excess:
                    pivots.extend([u,v])
        choices=[]
        if pivots:
            pivot=np.isin(i,pivots)&np.isin(j,pivots)
            candidates=keep[pivot[keep]]
            if len(candidates):
                hi=np.maximum(q[a,0],q[b,0])
                lo=np.minimum(q[a,0],q[b,0])
                outside=np.maximum(q[a:b+1,0]-hi,lo-q[a:b+1,0])
                reserve=np.minimum(outside[i[candidates]-a],outside[j[candidates]-a])
                k=candidates[np.lexsort((score[candidates],reserve))[-1]]
                choices.append(dict(robot=robot,event=index,i=int(i[k]),j=int(j[k]),
                                    saved_m=float(saved[k]),score=float(score[k])))
        for k in keep[np.argsort(-score[keep],kind='stable')]:
            if any(abs(times[i[k]]-times[x['i']])+abs(times[j[k]]-times[x['j']])<.05*span[k]
                   for x in choices):continue
            choices.append(dict(robot=robot,event=index,i=int(i[k]),j=int(j[k]),
                                saved_m=float(saved[k]),score=float(score[k])))
            if len(choices)>=per_event:break
        events.append((float(excess),choices))
    for _,group in sorted(events,key=lambda x:-x[0]):
        yield from group


def compact_detours(fleet,duration,clearance,pose,distance,*,limit=12,progress=None):
    """Try valve-off links on the limiting chain. Never drop all-arm overlap."""
    from .fleet_repair import check_peers,_sample_peers
    from .launch_alignment import overlap
    paths=dict(fleet['paths'])
    if not fleet['report']['passed']:return fleet
    report=fleet['report']
    chosen=[]
    tried=set()
    from .window_schedule import hold_at_node
    links=None
    for _ in range(limit):
        r=max(paths,key=lambda k:paths[k]['time_s'][-1])
        p=paths[r]
        link=None
        if links is None:
            from .wait_moves import _overlap
            from collections import Counter
            # A cut after the last common bead preserves all existing overlap.
            # Give distinct transfers a first attempt before retrying one turn.
            last=max((b for _,b in _overlap(x['events'] for x in paths.values())),default=0.)
            ranks=Counter()
            def priority(link):
                k=link['event']
                ranks[k]+=1
                return ranks[k],p['time_s'][link['i']]<last
            links=iter(sorted(detour_links(r,p),key=priority))
        for option in links:
            if option['saved_m']<.01:continue
            key=(r,option['event'],tuple(p['q7'][option['i']]),tuple(p['q7'][option['j']]))
            if key in tried:continue
            tried.add(key)
            link=option
            break
        if link is None:break
        if progress:progress(dict(stage='fleet_detour',robot_id=r,candidate=link))
        span=p['time_s'][link['j']]-p['time_s'][link['i']]
        result=shortcut(p,link,lambda t,x,y:duration(r,t,x,y,span),lambda t,x:clearance(r,t,x))
        if not result:continue
        short=result.pop('path')
        a=p['time_s'][link['i']]
        stop=p['time_s'][-1]
        before=overlap(paths)[0]
        # If the suffix now arrives too early, reserve a fraction of the
        # released time at the end of the validated valve-off link.
        for fraction in (1.,.75,.5,.25,.125,.1,.05):
            wait=result['saved_s']*(1.-fraction)
            idx=link['i']+1
            if wait and idx>=len(short['time_s'])-1:break
            test={**paths,r:hold_at_node(short,idx,wait) if wait else short}
            if overlap(test)[0]<before:continue
            if len(test)>1 and not _sample_peers(test,pose,distance,.007,np.arange(a,stop,.2))['passed']:
                continue
            proof=check_peers(test,pose,distance,step=.025)
            if not proof['passed']:continue
            chosen.append(dict(result,hold_s=wait,net_saved_s=result['saved_s']-wait))
            paths,report=test,proof
            links=None
            break
    return dict(fleet,paths=paths,report=report,detour_repair=dict(attempts=len(tried),accepted=chosen))


def shorten_return(fleet,duration,clearance,pose,distance,*,limit):
    """Join the last arm's return from inside a long dry edge.

    An existing waypoint can be too early for clearance, and the next one
    too late to overlap rail retraction and arm rotation. Keep the prefix
    on the exact same interpolant, then check the changed edge to park.
    """
    from .fleet_repair import check_peers
    paths=fleet['paths']
    if not limit or not paths or not fleet['report']['passed']:return fleet
    r=max(paths,key=lambda k:paths[k]['time_s'][-1])
    p=paths[r]
    t=p['time_s'];q=p['q7']
    e=p['events'][-1]
    if e['phase'] not in ('air','exit') or tuple(q[-1])!=tuple(q[0]):return fleet
    other=max((v['time_s'][-1] for k,v in paths.items() if k!=r),default=0.)
    if other>=t[-1]:return fleet
    a=t.index(e['start'])
    options=[]
    # Bound the number of proposals independently of command density.
    edges=sorted(range(a,len(t)-2),key=lambda j:t[j]-t[j+1])
    for i in edges[:max(1,int(np.sqrt(limit)))]:
        for k in range(1,8):
            f=k/8
            z=(1.-f)*np.asarray(q[i])+f*np.asarray(q[i+1])
            u=t[i]+f*(t[i+1]-t[i])
            dt=duration(r,e['tool'],z,np.asarray(q[-1]),t[-1]-u)
            if dt is None or not 0<dt<t[-1]-u-.001:continue
            options.append((max(other,u+dt),u+dt,i,u,z.tolist(),dt))
    for rank,(_,_,i,u,z,dt) in enumerate(sorted(options)[:limit],1):
        trial=dict(p,time_s=t[:i+1]+[u,t[-1]],q7=q[:i+1]+[z,q[-1]])
        link=dict(robot=r,event=len(p['events'])-1,i=i+1,j=i+2)
        change=shortcut(trial,link,lambda *args:dt,lambda tool,x:clearance(r,tool,x))
        if not change:continue
        updated={**paths,r:change['path']}
        proof=check_peers(updated,pose,distance,step=.025)
        if not proof['passed'] or proof['makespan_s']>=t[-1]:continue
        return dict(fleet,paths=updated,report=proof,return_trim=dict(
            robot=r,cut_s=u,original_edge=i,attempts=rank,samples=change['samples'],
            min_bound_m=change['min_bound_m'],saved_s=t[-1]-proof['makespan_s']))
    return fleet


def checked_chord(tool,x,y,duration,clearance,budget):
    if budget<=0:
        return None
    x,y=np.asarray(x),np.asarray(y)
    dt=duration(tool,x,y)
    if dt is None or not 0<dt<budget:return None
    for u in (.5,.25,.75,.1,.9):
        if not clearance(tool,x+(y-x)*u)>=.001:return None
    d=abs(y-x)
    n=int(np.ceil(max(2,dt/.025,d[0]/.004,max(d[1:])/.01)))
    minimum=float('inf')
    for z in np.linspace(x,y,n+1):
        gap=clearance(tool,z)
        if not gap>=.001:return None
        minimum=min(minimum,gap)
    return float(dt),float(minimum),n+1


def shortcut(path,link,duration,clearance):
    i,j=link['i'],link['j']
    t=path['time_s']
    q=path['q7']
    e=path['events'][link['event']]
    if e['phase'] not in ('air','exit','enter') or not e['start']<=t[i]<t[j]<=e['end']:
        raise ValueError('Expected a dry transfer')
    tool=e['tool']
    proof=checked_chord(tool,q[i],q[j],duration,clearance,t[j]-t[i])
    if not proof:return None
    dt,minimum,samples=proof
    saved=t[j]-t[i]-dt
    out=_splice(path,i,j,saved)
    return dict(path=out,saved_s=saved,samples=samples,min_bound_m=minimum,link=link)


def _splice(path,i,j,saved):
    t,q=path['time_s'],path['q7']
    def move(s):return s-saved if s>=t[j] else s
    out=dict(path,time_s=t[:i+1]+[move(s) for s in t[j:]],q7=q[:i+1]+q[j:],
             events=[dict(evt,start=move(evt['start']),end=move(evt['end'])) for evt in path['events']])
    _check_clock(out)
    return out



def ranked_returns(paths):
    """Give each intermediate return a turn before retrying the same visit."""
    groups={}
    for link in park_links(paths):
        groups.setdefault((link['robot'],link['park']),[]).append(link)
    for group in groups.values():
        q=np.asarray(paths[group[0]['robot']]['q7'])
        def key(link):
            a,b=q[link['i']],q[link['j']]
            home=q[link['park'],0]
            reserve=min(abs(a[0]-home),abs(b[0]-home))
            return -round(reserve,4),np.linalg.norm(a-b),-link['score']
        group.sort(key=key)
    for depth in range(max(map(len,groups.values()),default=0)):
        yield from sorted((g[depth] for g in groups.values() if depth<len(g)),
                          key=lambda x:(-x['saved_m'],-x['score']))


def compact_returns(chains,duration,clearance):
    """Shorten gun-off transfers before synchronizing the individual clocks."""
    paths=dict(chains['paths'])
    labels=list(chains['source_selections'])
    ranked=list(ranked_returns(paths))
    budget=2*len({(x['robot'],x['park'],k,x[k]) for x in ranked for k in ('i','j')})
    selected={}
    for link in ranked:
        r=link['robot']
        key=r,link['event']
        if key in selected:continue
        if not budget:break
        p=paths[r]
        a,b=(p['time_s'][link[k]] for k in ('i','j'))
        if any(s['robot_id']==r and a<s['time_s']<b for s in labels):continue
        budget-=1
        candidate=shortcut(p,link,lambda t,x,y:duration(r,t,x,y),
                           lambda t,x:clearance(r,t,x))
        if candidate:
            candidate.pop('path')
            selected[key]=candidate
    if not selected:return chains
    # Later edits first so earlier knot indices and selection times stay valid.
    for (r,_),candidate in sorted(selected.items(),reverse=True):
        link=candidate['link']
        i,j=link['i'],link['j']
        p=paths[r]
        t=p['time_s']
        def shift(v):return v-candidate['saved_s'] if v>=t[j] else v
        paths[r]=_splice(p,i,j,candidate['saved_s'])
        labels=[dict(s,time_s=shift(s['time_s'])) if s['robot_id']==r else s for s in labels]
    return dict(chains,paths=paths,source_selections=labels,joint_verified=False,
                compact_returns=list(selected.values()))


def retain_process_clock(fleet,duration,clearance,pose,distance,*,max_links=None):
    """Remove a dry park visit without shifting any dispensing reservation."""
    from .fleet_repair import _grid,_sample_peers,check_peers
    if not fleet['report']['passed']:
        raise ValueError('Expected a reviewed input fleet')
    paths=fleet['paths']
    ranked=list(ranked_returns(paths))
    if max_links is None:
        # Budget in distinct approach/departure anchors, not their product.
        max_links=2*len({(x['robot'],x['park'],k,x[k]) for x in ranked for k in ('i','j')})
    accepted=[]
    used=set()
    tried=0
    for link in ranked:
        r=link['robot']
        if (r,link['event']) in used:continue
        if tried>=max_links:break
        tried+=1
        p=paths[r]
        original=fleet['paths'][r]
        event=original['events'][link['event']]
        ev=p['events'].index(event)
        i,j=(p['time_s'].index(original['time_s'][link[k]]) for k in ('i','j'))
        e=p['events'][ev]
        result=shortcut(original,link,lambda t,x,y:duration(r,t,x,y),
                        lambda t,x:clearance(r,t,x))
        if result is None:continue
        a,b=p['time_s'][i],p['time_s'][j]
        hold=result['saved_s']
        for before in (True,False):
            t=a+hold if before else b-hold
            if not a<t<b:continue
            start,end=(a,t) if before else (t,b)
            pieces=[]
            if start>e['start']:pieces.append(dict(e,end=start))
            pieces.append(dict(e,phase='wait',start=start,end=end))
            if end<e['end']:pieces.append(dict(e,start=end))
            trial=dict(paths)
            trial[r]=dict(p,time_s=p['time_s'][:i+1]+[t]+p['time_s'][j:],
                          q7=p['q7'][:i+1]+[p['q7'][i if before else j]]+p['q7'][j:],
                          events=p['events'][:ev]+pieces+p['events'][ev+1:])
            _check_clock(trial[r])
            grid=(v for v in _grid(trial,.05) if a<=v<=b)
            if not _sample_peers(trial,pose,distance,.007,grid)['passed']:continue
            accepted.append(dict(link=link,hold_before=before,hold_s=hold,
                                 minimum_static_m=result['min_bound_m'],samples=result['samples']))
            used.add((r,link['event']))
            paths=trial
            break
    if accepted:
        report=check_peers(paths,pose,distance)
        if report['passed']:
            summary=dict(changes=accepted,tried=tried,saved_m=sum(a['link']['saved_m'] for a in accepted))
            return dict(fleet,paths=paths,report=report,fixed_clock_park=summary)
    return fleet


def reassign_park_time(fleet,duration,clearance,pose,distance,*,forecast=None,progress=None,
                       max_links=72,max_reviews=2):
    """Keep existing simultaneous dispensing and remove redundant returns."""
    from .align_glue import intersections
    from .window_schedule import hold_at_node
    from .wait_repair import repair_waits
    if not fleet['report']['passed']:
        raise ValueError('Expected a reviewed input fleet')
    paths=fleet['paths']
    after=max((b for _,b in intersections(paths)),default=0.)
    ranked=sorted(park_links(paths,after=after),key=lambda x:-x['score'])
    reviews=0
    for link in ranked[:max_links]:
        r=link['robot']
        result=shortcut(paths[r],link,lambda t,x,y:duration(r,t,x,y),
                        lambda t,x:clearance(r,t,x))
        if result is None:
            continue
        trial=dict(paths)
        trial[r]=hold_at_node(result.pop('path'),link['i'],result['saved_s'])
        if progress:progress(dict(stage='dry_shortcut',**result))
        selected={r:next(i for i,e in enumerate(trial[r]['events'])
                         if e['phase']=='wait' and e['start']==paths[r]['time_s'][link['i']])}
        for k in sorted(trial,key=lambda k:-trial[k]['time_s'][-1]):
            if k==r or len(selected)>=4:continue
            indices=[i for i,e in enumerate(trial[k]['events']) if e['phase']=='wait' and
                     e['start']>=after and trial[k]['time_s'].index(e['end'])-
                     trial[k]['time_s'].index(e['start'])==1]
            if indices:selected[k]=indices[-1]
        tick=2.
        while np.prod([2+(10.+trial[k]['events'][i]['end']-trial[k]['events'][i]['start'])/tick
                       for k,i in selected.items()])>450000:
            tick*=2
        out=repair_waits(trial,selected,pose,distance,tick=tick,max_delay=10.,
                         limit=3000,forecast=forecast,progress=progress)
        if out and out['report']['makespan_s']<fleet['report']['makespan_s']-1e-6:
            result.update(wait_changes=out['delta'],tried=out['tried'],
                          fleet_saved_s=fleet['report']['makespan_s']-out['report']['makespan_s'])
            return dict(fleet,paths=out['paths'],report=out['report'],park_repair=result)
        reviews+=1
        if reviews>=max_reviews:break
    return fleet
