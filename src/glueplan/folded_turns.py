"""Generate folded shoulder and wrist proposals for a rail-mounted arm."""
from heapq import heappush, heappop
import numpy as np


def folded_turns(outer, anchor, bounds):
    """Rotate the base only after retracting the shoulder at the current rail.

    Both states and all proposal angles are expressed in registered arm axes.
    The caller must qualify each sweep, including self-clearance and timing.
    """
    x=np.asarray(outer,float)
    a=np.asarray(anchor,float)
    lo,hi=np.asarray(bounds,float).T
    if len(lo)!=7:
        return
    h=a.copy()
    h[0]=x[0]
    for fraction in (.95,.82,.65,.5):
        pitch=a[2]+a[3]
        elbow=hi[3]*fraction
        for wrist in (.91*lo[5],.68*lo[5],.91*hi[5],a[5]):
            z=x.copy()
            z[2:6]=pitch-elbow,elbow,a[4],wrist
            if np.any(z<lo) or np.any(z>hi):
                continue
            w=z.copy()
            w[1]=a[1]
            points=[a]
            for q in (h,w,z,x):
                if not np.array_equal(points[-1],q):
                    points.append(q)
            yield points

def folded_entry(path,modes,arm,free,budget,seed=540):
    """Search outward from process knots, then retract and turn at a rail end.

    The sparse path is a proposal only, subject to dense downstream checks.
    """
    times=np.asarray(path['time_s'])
    mask=np.zeros(len(times),bool)
    for e in path['events']:
        if e['phase']in ('air','enter','exit'): mask|=(times>=e['start'])&(times<=e['end'])
    ids=np.flatnonzero(mask)
    if not len(ids):return None,0
    anchor=np.asarray(path['q7'][ids[0]],float)
    scale=np.array([1.15,1.,1.3,1.3,.45,.6,.24])
    lo,hi=np.asarray(arm.axis_bounds,float).T
    rng=np.random.default_rng(seed)
    memo={}
    def safe(x):
        v=tuple(x)
        if v not in memo:
            if len(memo)>=budget:return False
            memo[v]=free(x)
        return memo[v]
    nodes=[]; queue=[]; seen=set()
    ref=np.array([q for m in modes for q in m['process']['q7']])
    center=np.mean(ref,axis=0)
    side=np.sign(center[1])
    gate=center.copy()
    gate[0]=lo[0] if center[0]<np.mean([lo[0],hi[0]]) else hi[0]
    gate[1]=side*.92*max(abs(lo[1]),abs(hi[1]))
    gate[2:6]=[-.025*abs(lo[2]),.115*hi[3],anchor[4],.025*hi[5]]
    gate=np.clip(gate,lo,hi)
    def cost(q):return np.linalg.norm((q-gate)*scale,axis=-1)
    def straight(x,y):
        n=max(2,int(np.ceil(np.max(abs(y-x)*[22,23,24,24,9,14,7]))))
        return all(safe(x+f*(y-x))for f in np.linspace(0,1,n+1)[1:])
    def push(x,source,parent,dist):
        key=tuple(np.rint(x*scale/.028).astype(int))
        if key in seen:return
        seen.add(key)
        d=cost(x)
        h=len(nodes);nodes.append((x,source,parent,dist,d))
        heappush(queue,(d+.07*dist,h))
    for k,m in enumerate(modes):
        for j,x in enumerate(m['process']['q7']):
            push(np.asarray(x),(k,j),-1,0.)
    previous=float('inf')
    while queue and len(memo)<budget:
        _,h=heappop(queue)
        x,source,_,dist,d=nodes[h]
        if d<.15 and (d<previous-.045 or d<1e-8):
            previous=d
            for line in folded_turns(x,anchor,arm.axis_bounds):
                if all(straight(a,b) for a,b in zip(line,line[1:])):
                    via=[q.tolist() for q in line[1:-1]]
                    while h>=0:
                        q,source,h,_,_=nodes[h]
                        if h>=0:via.append(q.tolist())
                    k,j=source
                    return dict(mode_index=k,process_index=j,bridge=dict(
                        index=int(ids[0]),via=via,u=modes[k]['process']['source_u'][j])),len(memo)
        target=gate
        u=target-x
        candidates=[]
        for v in (u,u*[1,1,1,1,0,0,0],u*[0,0,0,0,1,1,1],u*[1,1,0,0,0,0,0],
                  u*[0,0,1,1,0,1,0],u*[0,0,0,0,0,1,0]):
            n=np.linalg.norm(v*scale)
            if n>1e-8:candidates.append(x+v*min(1.,.12/n))
        for i in range(20):
            v=rng.normal(size=7)
            v=v/np.linalg.norm(v)+u*scale/max(d,.01)*(1 if i%2 else .3)
            candidates.append(x+v*(.095 if i%3 else .052)/np.linalg.norm(v)/scale)
        options=np.clip(candidates,lo,hi)
        quality=cost(options)
        added=0
        for j in quality.argsort():
            y=options[j]
            key=tuple(np.rint(y*scale/.028).astype(int))
            if key in seen:continue
            # Reject at blocked subintervals and grow only the connected prefix.
            delta=y-x
            n=max(1,int(np.ceil(np.max(abs(delta)*[30,40,40,40,15,20,8]))))
            z=x
            for i in range(1,n+1):
                p=x+delta*(i/n)
                if not safe(p):break
                z=p
            if np.linalg.norm((z-x)*scale)<.015:continue
            before=len(nodes)
            push(z,source,h,dist+np.linalg.norm((z-x)*scale))
            added+=len(nodes)-before
            if added>=3 or len(memo)>=budget:break
    return None,len(memo)

def join_turns(first,second,check):
    """Join closed trips by switching outlets during a checked dry wrist turn.

    check(tool_a,tool_b,q0,q1) returns qualified seconds or None.
    """
    if first['robot']!=second['robot'] or any(x['stage']!='static_pass' for x in (first,second)):
        raise ValueError('Expected two checked trips of one robot')
    a,b=first['trip'],second['trip']
    if a['q7'][0]!=b['q7'][-1]:return None
    x,y=a['events'][-1],b['events'][0]
    options=[]
    for i in range(a['time_s'].index(x['start']),len(a['q7'])):
        for j in range(1,b['time_s'].index(y['end'])+1):
            if a['q7'][i][:-1]==b['q7'][j][:-1]:
                options.append((a['time_s'][i]-b['time_s'][j],i,j))
    for _,i,j in sorted(options):
        dt=check(x['tool'],y['tool'],a['q7'][i],b['q7'][j])
        if dt is None:continue
        if not np.isfinite(dt) or dt<0 or (not dt and a['q7'][i]!=b['q7'][j]):
            raise ValueError('Invalid wrist turn duration')
        t=a['time_s'][:i+1]
        q=a['q7'][:i+1]
        if dt:
            t.append(t[-1]+dt)
            q.append(b['q7'][j])
        offset=t[-1]
        t.extend(offset+(v-b['time_s'][j]) for v in b['time_s'][j+1:])
        q.extend(b['q7'][j+1:])
        def shift(v):return offset+(v-b['time_s'][j])
        events=a['events'][:-1]
        if offset>x['start']:
            events.append(dict(x,phase='air',end=offset))
        if shift(y['end'])>offset:
            events.append(dict(y,start=offset,end=shift(y['end'])))
        if events[-1]['phase']!='air':
            continue
        events.extend(dict(e,start=shift(e['start']),end=shift(e['end'])) for e in b['events'][1:])
        tasks=[e['task'] for e in events if e['phase']=='glue']
        if len(tasks)!=len(set(tasks)):raise ValueError('Repeated stroke')
        return dict(stage='static_pass',robot=first['robot'],anchor=first['anchor'],
                    group_tasks=tasks,trip=dict(q7=q,time_s=t,events=events),joint_verified=False)
