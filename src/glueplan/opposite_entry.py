"""Transfer the order of rail travel and arm rotation between opposite arms."""
import numpy as np
from .reflected_seeds import reflected_neighbors


def _mirror_trace(q, source, target):
    local=target.base_zero[:3,:3].T@np.diag([1.,-1.,1.])@source.base_zero[:3,:3]
    axes=-source.axes@local.T
    if axes.shape!=target.axes.shape:
        return None
    signs=np.sign((axes*target.axes).sum(axis=1))
    if not np.allclose(axes,target.axes*signs[:,None]):
        return None
    trace=np.array(q,dtype=float,copy=True)
    trace[:,1:]*=signs
    trace[:,0]=(source.base_zero[0,3]+source.rail_sign*trace[:,0]-target.base_zero[0,3])/target.rail_sign
    return trace


def return_gates(paths, modes, arms, centre_y):
    """An opposite arm's valve-off return can enter a different aperture.

    No source TCP, source start or source collision certificate is reused.
    Only the recipient's seven-axis limits and original target stroke apply.
    """
    from scipy.spatial import cKDTree
    target=arms[modes[0]['robot'],modes[0]['tool']]
    lo,hi=np.asarray(target.axis_bounds).T
    scale=np.array([1.5,1.,1.,1.,.45,.55,.35])
    right=[(m['task'],x) for m in modes for x in m['process']['q7']]
    tree=cKDTree(np.array([x for _,x in right])*scale)
    for robot,p in paths.items():
        for e in p['events']:
            if e['phase']!='exit' or not e.get('task'):
                continue
            source=arms[robot,e['tool']]
            if (source.base_zero[1,3]-centre_y)*(target.base_zero[1,3]-centre_y)>=0:
                continue
            i,j=(p['time_s'].index(e[k]) for k in ('start','end'))
            if j-i<2 or not np.array_equal(p['q7'][0],p['q7'][j]):
                continue
            q=_mirror_trace(p['q7'][i:j+1][::-1],source,target)
            if q is None:
                continue
            q[:,0]=np.clip(q[:,0],lo[0],hi[0])
            d,k=tree.query(q[1:]*scale)
            h=int(np.argmin(d))
            if d[h]>.30 or (q[1:h+2]<lo).any() or (q[1:h+2]>hi).any():
                continue
            yield right[k[h]][0],e['task'],q[:h+2],'return'


def _reshape_return(q,arm,valid):
    """Bend a blocked subarc with a cosine taper. Endpoints stay fixed."""
    blocked=np.flatnonzero([not valid(x) for x in q])
    if not len(blocked):
        return q
    i,j=int(blocked[0]),int(blocked[-1])
    if j-i+1!=len(blocked) or i==0 or j==len(q)-1:
        return None
    span=min(6,i,len(q)-1-j)
    center=(i+j)//2
    win=np.arange(i-span+1,j+span)
    weight=.5+.5*np.cos(np.pi*np.maximum(0,np.maximum(i-win,win-j))/span)
    # Prefer lateral and vertical deflection before moving the slide.
    J=arm.point_and_jacobian(q[center])[2]
    dirs=[]
    for row in J[[1,2,0]]:
        v=row.copy()
        v[0]=0.
        if v@v>1e-12:
            dirs.append(v/(v@v))
    dirs.append(np.eye(7)[0])
    for size in (.04,.018,.08,.008,.14):
        for v in dirs:
            for sign in (-1.,1.):
                y=q.copy()
                y[win]+=weight[:,None]*(sign*size*v)
                if not all(valid(y[k]) for k in blocked):
                    continue
                if not all(valid(y[k]+f*(y[k+1]-y[k])) for k in range(i-1,j+1)
                           for f in (.5,.2,.8)):
                    continue
                if all(valid(y[k]) and valid((y[k]+y[k-1])*.5) for k in range(win[0],win[-1]+2)):
                    return y
    return None


def reverse_entry(gates, modes, arm, start, index, check, budget):
    """Return an unverified bridge only. The caller rechecks both traversals."""
    scale=np.array([1.5,1.,1.,1.,.45,.55,.35])
    lo,hi=np.asarray(arm.axis_bounds).T
    cache={}
    class Exhausted(Exception):
        pass
    def valid(x):
        if (x<lo).any() or (x>hi).any():
            return False
        k=tuple(x)
        if k not in cache:
            if len(cache)>=budget:
                raise Exhausted
            cache[k]=check(x)
        return cache[k]
    ranked=[]
    for task,donor,trace,_ in gates:
        ends=[(np.linalg.norm((trace[-1]-x)*scale),j,h)
              for j,m in enumerate(modes) if m['task']==task
              for h,x in enumerate(m['process']['q7'])]
        if ends:
            cost,j,h=min(ends)
            ranked.append((cost,j,h,donor,trace))
    try:
        for _,j,h,donor,trace in sorted(ranked,key=lambda z:z[0]):
            q=trace.copy()
            q[0]=start
            seq=_reshape_return(q,arm,valid)
            if seq is None:
                continue
            m=modes[j]
            end=m['process']['q7'][h]
            if not all(valid(seq[-1]+f*(end-seq[-1])) for f in (.5,.125,.875,.25,.75)):
                continue
            via=[]
            prev=start
            for x in seq[1:]:
                if not np.array_equal(x,prev):
                    via.append(x.tolist())
                    prev=x
            if via and np.array_equal(via[-1],end):
                via.pop()
            if not via and np.array_equal(start,end):
                continue
            return dict(task=m['task'],mode_index=j,process_index=h,index=index,joined=True,
                        donor=donor,method='reverse_exit',closest=0.,escapes=0,
                        bridge=dict(index=index,via=via,u=m['process']['source_u'][h])),len(cache)
    except Exhausted:
        pass
    return None,len(cache)


def opposite_gates(paths, curves, modes, arms, centre_y):
    target=arms[modes[0]['robot'],modes[0]['tool']]
    launches={}
    events={e['task']:(r,i) for r,p in paths.items()
            for i,e in enumerate(p['events']) if e['phase']=='glue'}
    for _,task,key in reflected_neighbors(curves,events,{m['task'] for m in modes},centre_y=centre_y):
        r,i=events[key]
        p=paths[r]
        event=p['events'][i]
        source=arms[r,event['tool']]
        if (source.base_zero[1,3]-centre_y)*(target.base_zero[1,3]-centre_y)>=0:
            continue
        while i and p['events'][i-1]['phase'] in ('air','enter'):
            i-=1
        start=p['time_s'].index(p['events'][i]['start'])
        end=p['time_s'].index(event['start'])
        q=_mirror_trace(p['q7'][start:end+1],source,target)
        if q is None:
            continue
        span=np.ptp(target.axis_bounds[0])
        moves=np.flatnonzero(abs(np.diff(q[:,0]))>span/8)+1
        for a,b in zip(moves,moves[1:]):
            if b-a>=2 and (q[a,0]-q[a-1,0])*(q[b,0]-q[b-1,0])<0:
                yield task,key,q[a:b+1]
        # A local air transfer may start inside the cabin. Follow the same
        # excursion back to park and retain the first coordinated turn.
        park=next((j for j in range(start,-1,-1) if np.array_equal(p['q7'][j],p['q7'][0])),None)
        if park is None or (r,park) in launches:continue
        first=next((e for e in p['events'] if e['start']>=p['time_s'][park]
                    and e['phase']!='wait'),None)
        if not first or first['phase'] not in ('enter','air'):continue
        turn=_mirror_trace(p['q7'][park:min(end+1,park+193)],source,target)
        if len(turn)<8 or np.ptp(turn[:,1])<np.pi/2:continue
        launches[r,park]=(task,key,turn,'launch')
    yield from launches.values()
    yield from return_gates(paths,modes,arms,centre_y)


def staged_roots(gates, arm, air, indices, check, budget):
    """Screen transfer prefixes only. Full swept checks follow in recover_trip."""
    lo,hi=arm.axis_bounds.T
    scale=np.array([1.5,1,1,1,.45,.55,.35])
    tested={}
    roots=[]
    def ok(q):
        if not np.all((lo<=q)&(q<=hi)):
            return False
        k=tuple(q)
        if k not in tested:
            if len(tested)>=budget:
                return False
            tested[k]=check(q)
        return tested[k]
    for gate in gates:
        task,donor,trace=gate[:3]
        if len(gate)==4 and gate[3]=='launch':
            # Source poses are proposals only. The recipient starts at its
            # own dry park knot and must recheck every edge before execution.
            for shift in (0.,-2*np.pi,-np.pi,np.pi,2*np.pi):
                if len(tested)>=budget:return roots,len(tested)
                prefix=[]
                last=None
                for row in trace[1:]:
                    q=row.copy()
                    q[-1]+=shift
                    if not ok(q):break
                    prefix.append(q.tolist())
                    if abs(q[1]-trace[0,1])<np.pi/2 or (last is not None and np.linalg.norm(q-last)<.1):
                        continue
                    last=q
                    roots.append((task,donor,int(indices[0]),prefix.copy()))
            continue
        for shift in (0.,np.pi,-np.pi,2*np.pi,-2*np.pi):
            if len(tested)>=budget:
                return roots,len(tested)
            prefix=trace.copy()
            prefix[:,-1]+=shift
            if not all(ok(x) for x in prefix):
                continue
            first=prefix[0]
            for j in np.argsort(np.linalg.norm((air-first)*scale,axis=1))[:8]:
                endpoint=first.copy()
                endpoint[0]=air[j,0]
                for mid in ([],[endpoint]):
                    seq=[air[j],*mid,*prefix]
                    if all(ok(x+u*(y-x)) for x,y in zip(seq,seq[1:])
                           for u in (.5,.15,.85,.32,.68,.05,.95)):
                        roots.append((task,donor,int(indices[j]),[x.tolist() for x in seq[1:]]))
                        break
                else:
                    continue
                break
    return roots,len(tested)
