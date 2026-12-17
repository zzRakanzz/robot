"""Learn a station-local order of arm and aperture trials. No saved route input."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from aperture import Portal, wrist_seeds
from glueplan.rail_seeds import follow_target


def rail_layout(regs, reference):
    """Classify the declared carriage intervals in world coordinates."""
    arms={}
    for r,v in regs.items():
        origin=np.array(v['world_from_base_zero_m'])[:3,3]
        axis=np.array(v['e1_world_displacement_per_m'],float)
        if not np.allclose(abs(axis),[1,0,0],rtol=0,atol=1.e-12):
            raise ValueError('The current analytic solver requires a longitudinal X rail')
        low,high=v['fixed_e1_interval_m']
        a,b=sorted(origin[0]+axis[0]*np.array([low,high]))
        arms[r]=dict(track=v['rail_id'],axis=axis,x_m=[a,b],span_m=high-low,
                     yz_m=origin[1:],park_x_m=origin[0]+axis[0]*v['initial_q7'][0])
    pairs=[]
    for i,j in combinations(arms,2):
        u,v=arms[i],arms[j]
        if not np.allclose(u['yz_m'],v['yz_m'],atol=1.e-6,rtol=0):
            continue
        gap=max(u['x_m'][0],v['x_m'][0])-min(u['x_m'][1],v['x_m'][1])
        shared=u['track']==v['track']
        if shared:
            raise ValueError(f'Shared carriage track {i}/{j} needs an order and carriage separation model')
        pairs.append(dict(arms=[i,j],signed_gap_m=gap,relation='adjacent' if
                     abs(gap)<1.e-6 else ('disjoint' if gap>0 else 'overlap')))
    return dict(arms=arms,collinear_pairs=pairs,reference_span_m=reference,
                interval_source='execution_robots.fixed_e1_interval_m')


def features(m,park,window,plane,curve,direction,entry):
    """All offsets relative to carriage travel, arm reach or opening."""
    pts=np.asarray(curve)
    x,y,z=pts.mean(axis=0)
    wx,wz,radius=window
    a,b=sorted(m.base_zero[0,3]+m.rail_sign*m.axis_bounds[0])
    span=b-a
    start=m.base_zero[0,3]+m.rail_sign*park
    scale=sum(np.linalg.norm(v) for v in np.diff(m.pivots,axis=0))
    return [(x-a)/span,(wx-a)/span,(wx-start)/span,
            max(0.,a-wx,wx-b)/span,span/scale,direction*(x-wx)/scale,
            abs(y-plane)/scale,(z-wz)/scale,radius/scale,
            abs(m.base_zero[1,3]-plane)/scale,
            np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()/scale,
            *list(np.ptp(pts,axis=0)/scale),direction,entry]


def learn(X,y):
    """Train both layers on this installation's binary observations."""
    y=np.asarray(y,float)
    if min(y.sum(),len(y)-y.sum())<3:return
    X=np.asarray(X,float)
    center=X.mean(0)
    spread=X.std(0).clip(.05)
    x=np.clip((X-center)/spread,-4,4)
    rng=np.random.default_rng(5701)
    W=rng.normal(0.,1./np.sqrt(x.shape[1]),(x.shape[1],12))
    b=np.zeros(12)
    v=rng.normal(0.,1./np.sqrt(12),12)
    c=0.
    w=np.where(y>0,.5/y.sum(),.5/(len(y)-y.sum()))
    for _ in range(100):
        H=np.tanh(x@W+b)
        dz=w*(1/(1+np.exp(-(H@v+c)))-y)
        dh=dz[:,None]*v*(1-H*H)
        W-=.12*(x.T@dh+.003*W)
        b-=.12*dh.sum(0)
        v-=.12*(H.T@dz+.003*v)
        c-=.12*dz.sum()
    return dict(center=center,spread=spread,W=W,b=b,v=v,c=c)


def rank(model,X):
    x=np.clip((np.asarray(X)-model['center'])/model['spread'],-4,4)
    return np.tanh(x@model['W']+model['b'])@model['v']+model['c']


def observe(a,openings,choices):
    """One small, equal probe budget per arm/segment. No solution is cached."""
    groups=defaultdict(dict)
    for k,seq in choices.items():
        for g in seq:groups[g][k]=a.curves[k]
    rows={}
    for (r,i,d,e),tasks in groups.items():
        win,plane,_,_=openings[r]
        t=min((t for who,t in a.arms if who==r),key=lambda t:abs(1-a.arms[r,t].spray_axis[2]))
        arm=a.arms[r,t]
        p=Portal(arm,win[i],plane,lambda q:a.clear(r,t,q)>=.001,direction=d)
        for k,curve in tasks.items():
            x=features(arm,a.regs[r]['initial_q7'][0],win[i],plane,curve,d,e)
            park=np.asarray(a.regs[r]['initial_q7'])
            seconds=float(np.linalg.norm(np.diff(curve,axis=0),axis=1).sum())/a.cfg['dispense_tcp_speed_limit_m_s']
            approach=abs(x[2])*float(np.ptp(arm.axis_bounds[0]))/a.speeds[0]
            rows[k,r]=dict(task=k,arm=r,window=i,features=x,tries=0,clear=None,
                          dispense_s=seconds,approach_s=approach,rail_s=approach)
        done=set()
        for k,j,q in wrist_seeds(p,tasks,len(tasks),done,power=7):
            row=rows[k,r]
            pose=follow_target(arm,q,tasks[k][j],iterations=12)
            row['tries']+=1
            row['clear']=bool(p.allowed(pose))
            if row['clear']:
                axis_times=abs(pose-park)/a.speeds
                row.update(approach_s=float(axis_times.max()),rail_s=float(axis_times[0]))
            if row['clear'] or row['tries']>=3:done.add(k)
            if len(done)==len(tasks):break
    return rows


def adapt(rows,choices):
    """Balance a provisional assignment before expensive full-curve checks."""
    from ortools.sat.python import cp_model
    data=[v for v in rows.values() if v['clear'] is not None]
    model=learn([v['features']for v in data],[v['clear']for v in data])
    scheduler=cp_model.CpModel()
    busy=defaultdict(list)
    penalties=[]
    selected={}
    predicted=0
    for k,seq in choices.items():
        if not seq:continue
        for r,*_ in seq:
            item=rows[k,r]
            item['score']=float(rank(model,item['features'])) if model else 0.
        passed=[g for g in seq if rows[k,g[0]]['clear']]
        pool=passed or seq[:1]
        predicted+=int(max(pool,key=lambda g:rows[k,g[0]]['score'])!=seq[0])
        selected[k]=[]
        for g in pool:
            r=g[0]
            item=rows[k,r]
            active=scheduler.new_bool_var('')
            selected[k].append((g,active))
            # Time from park is a proxy for the two dry transfers before
            # the actual predecessor/successor are known.
            duration=item['dispense_s']+2*item['approach_s']
            cost=max(1,round(duration*1000))
            busy[r].append(cost*active)
            risk=1./(1.+np.exp(item['score']))
            penalties.append(round(1000*(duration*risk+item['rail_s']))*active)
        scheduler.add_exactly_one([v for g,v in selected[k]])
    upper=1+sum(round(1000*(v['dispense_s']+2*v['approach_s']))+1 for v in rows.values())
    peak=scheduler.new_int_var(0,upper,'peak_ms')
    for values in busy.values():scheduler.add(peak>=sum(values))
    scheduler.minimize(peak)
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.max_deterministic_time=1.
    feasible=(cp_model.FEASIBLE,cp_model.OPTIMAL)
    if solver.solve(scheduler) not in feasible:raise RuntimeError('No provisional assignment')
    first={k:next(g for g,v in seq if solver.value(v)) for k,seq in selected.items()}
    scheduler.add(peak<=solver.value(peak))
    scheduler.minimize(sum(penalties))
    if solver.solve(scheduler) in feasible:
        first={k:next(g for g,v in seq if solver.value(v)) for k,seq in selected.items()}
    counts=defaultdict(int)
    loads=defaultdict(float)
    changed=0
    for k,g in first.items():
        seq=choices[k]
        changed+=int(g!=seq[0])
        counts[g[0]]+=1
        row=rows[k,g[0]]
        loads[g[0]]+=row['dispense_s']+2*row['approach_s']
        choices[k]=[g]+sorted([z for z in seq if z!=g],
                              key=lambda z:-rows[k,z[0]]['score'])
    stats=dict(candidates=len(rows),observed=len(data),positive=sum(v['clear'] for v in data),
               trained=model is not None,score_only_changes=predicted,first_arm_changed=changed,
               first_trials=dict(counts),estimated_load_s=dict(loads))
    return stats,model
