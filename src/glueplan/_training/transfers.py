"""Select and qualify gun-off transfers between ordered uninterrupted strokes."""
from math import ceil
import numpy as np
from ortools.sat.python import cp_model
from glueplan.insertions import _check_clock
from glueplan.window_schedule import _join, _slice


def circuit(weights):
    """A single directed tour starting at the common parked pose."""
    model = cp_model.CpModel()
    edges = [(i,j,model.new_bool_var("")) for i,j in weights]
    model.add_circuit(edges)
    model.minimize(sum(round(10000*weights[i,j])*x for i,j,x in edges))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_deterministic_time = .45
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return
    chain = {i:j for i,j,x in edges if solver.value(x)}
    order=[0]
    while chain[order[-1]]:
        order.append(chain[order[-1]])
    return order+[0]


def checked_air(a,b,dt,clearance,margin=.001):
    """Discrete geometry test for a speed-qualified linear connector."""
    d=abs(b-a)
    n=max(2,ceil(dt/.025),ceil(d[0]/.004),ceil(max(d[1:])/.01))
    def probe(f):
        return clearance(a if f==0. else b if f==1. else a+f*(b-a))
    previous=probe(0.)
    if not previous>=margin:
        return False
    for i in range(1,n+1):
        now=probe(i/n)
        if not now>=margin:
            return False
        if min(previous,now)<=margin+.0001:
            middle=probe((i-.5)/n)
            if not middle>=margin:
                return False
            if middle<=margin+.0001 and any(not probe((i-x)/n)>=margin for x in (.25,.75)):
                return False
        previous=now
    return True


def route_transfers(trips, speeds, clearance, duration, *, rounds=6, notify=None, keep_order=False):
    """For a single mounted tool with selectable outlets, no ordering locks.

    trips are reviewed closed single-bead excursions from the same solve.
    duration(tool,a,b) must return a speed-qualified time for a dry transfer.
    clearance includes tool, workpiece shifts and self collision. The returned
    path is a proposal. Review all pairs on a common clock before accepting.
    """
    if not trips:
        raise ValueError('No strokes')
    items={i:p for i,p in enumerate(trips,1)}
    incoming={}; outgoing={}; active={}; begin={}; end={}
    park=trips[0]['q7'][0]
    speeds=np.asarray(speeds)
    if speeds.shape!=(7,) or not np.isfinite(speeds).all() or min(speeds)<=0:
        raise ValueError('Invalid axis speeds')
    for i,p in items.items():
        _check_clock(p)
        if (p['q7'][0]!=park or p['q7'][-1]!=park or
            [e['phase'] for e in p['events']]!=['air','glue','exit']):
            raise ValueError('Expected single strokes sharing one stationary park')
        a,e,b=p['events']
        if not e.get('task') or any(z['task']!=e['task'] for z in (a,b)):
            raise ValueError('Mixed task')
        t,q=p['time_s'],p['q7']
        first=t.index(e['start']);last=t.index(e['end'])
        incoming[i]={tuple(q[k]):k for k in range(first)}
        outgoing[i]={tuple(q[k]):k for k in range(len(q)-1,last,-1)}
        active[i]=_slice(p,e['start'],e['end'])
        begin[i]=np.array(q[first],float)
        end[i]=np.array(q[last],float)
    names={i:p['events'][1]['task'] for i,p in items.items()}
    if len(set(names.values()))!=len(items):
        raise ValueError('Repeated stroke')
    fallback={}
    for i,p in items.items():
        t=p['time_s']
        fallback[0,i]=p['events'][1]['start'],None,0
        fallback[i,0]=t[-1]-p['events'][1]['end'],len(t)-1,None
        for j,r in items.items():
            if i==j:continue
            fallback[i,j]=min((t[outgoing[i][q]]-p['events'][1]['end']+
                          r['events'][1]['start']-r['time_s'][incoming[j][q]],
                          outgoing[i][q],incoming[j][q])
                          for q in outgoing[i].keys()&incoming[j].keys())
    known={key:v[0] for key,v in fallback.items()}
    # Optimize over admissible axis-time lower bounds first. Pay for detailed
    # collision checks only on selected transfers, caching failures locally.
    pending={(i,j):float(max(abs(end[i]-begin[j])/speeds)) for i,j in known if i and j}
    pending={k:v for k,v in pending.items() if 0<v<known[k]}
    new=set()
    tried=0
    sequence=[0,*items,0] if keep_order else None
    for _ in range(rounds):
        order=sequence or circuit({**known,**pending})
        if order is None:break
        selected=[k for k in zip(order,order[1:]) if k in pending]
        if not selected:break
        for i,j in selected:
            del pending[i,j]
            a,b=end[i],begin[j]
            tool=items[j]['events'][1]['tool']
            if any(not clearance(tool,a+f*(b-a))>=.001 for f in (.5,.25,.75)):
                continue
            dt=duration(tool,a,b)
            if dt is None or not np.isfinite(dt) or not dt>0 or dt>=known[i,j]:
                continue
            tried+=1
            if checked_air(a,b,dt,lambda q:clearance(tool,q)):
                known[i,j]=float(dt)
                new.add((i,j))
        if notify:
            notify(dict(round=_+1,selected=len(selected),tested=tried,clear=len(new)))
    order=sequence or circuit(known)
    if order is None:return
    parts=[];used=[]
    def cut(p,idx,lo,hi):
        t=p['time_s']
        return dict(time_s=[x-t[lo] for x in t[lo:hi+1]],q7=p['q7'][lo:hi+1],
                    events=[dict(p['events'][idx],start=0.,end=t[hi]-t[lo])])
    for i,j in zip(order,order[1:]):
        if (i,j) in new:
            dt=known[i,j]
            parts.append(dict(time_s=[0.,dt],q7=[end[i].tolist(),begin[j].tolist()],
                         events=[dict(items[j]['events'][0],start=0.,end=dt)]))
            used.append((names[i],names[j],dt))
        else:
            _,x,y=fallback[i,j]
            if i:
                p=items[i]
                parts.append(cut(p,2,p['time_s'].index(p['events'][1]['end']),x))
            if j:
                p=items[j]
                parts.append(cut(p,0,y,p['time_s'].index(p['events'][1]['start'])))
        if j:parts.append(active[j])
    return _join(parts),dict(order=[names[i] for i in order if i],direct=used,
                              tested=tried,clear=len(new))


def shorten_transfers(path, clearance, duration):
    """Try a dry straight transfer between consecutive beads, in input order.

    The input may contain only optional air/exit movements between beads.
    Preserve each wait, hold, and any other phase as a barrier.
    """
    _check_clock(path)
    ev=path['events']
    t=path['time_s']
    q=path['q7']
    pos={s:i for i,s in enumerate(t)}
    on=[j for j,e in enumerate(ev) if e['phase']=='glue']
    cursor=0.
    parts=[];used=[]
    for i,j in zip(on,on[1:]):
        if j<=i+1 or any(e['phase'] not in ('air','exit') for e in ev[i+1:j]):
            continue
        out=ev[i];enter=ev[j]
        start=out['end'];stop=enter['start']
        x,y=q[pos[start]],q[pos[stop]]
        if x==y:continue
        a=np.asarray(x);b=np.asarray(y)
        tool=enter['tool']
        if any(not clearance(tool,a+f*(b-a))>=.001 for f in (.5,.25,.75)):
            continue
        dt=duration(tool,a,b)
        if dt is None or not np.isfinite(dt) or not 0<dt<stop-start-.001:
            continue
        if not checked_air(a,b,dt,lambda v:clearance(tool,v)):
            continue
        parts.append(_slice(path,cursor,start))
        parts.append(dict(time_s=[0.,float(dt)],q7=[x,y],
                          events=[dict(enter,phase='air',start=0.,end=float(dt))]))
        used.append((out['task'],enter['task'],float(dt)))
        cursor=stop
    if not used:
        return path,[]
    parts.append(_slice(path,cursor,t[-1]))
    return _join(parts),used
