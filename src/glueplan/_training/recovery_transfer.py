"""Extend this run's certified single-arm excursions to pending original curves."""
from functools import lru_cache
from collections import Counter
import numpy as np
from window_batch import branch_options,nearby_seeds
from glueplan.rail_seeds import follow_target
from glueplan.route_recovery import follow_seed,recover_trip

def growth(a,r,k,modes,layers,counts):
    tools={t:m for (rob,t),m in a.arms.items() if rob==r}
    from cold_station import hold
    parked=hold(a.regs[r])
    goal=a.curves[k]
    @lru_cache(12000)
    def check(t,q):return a.clear(r,t,np.array(q))
    # Transfer a wrist state from another curve. Every new motion is re-evaluated.
    ranked=nearby_seeds(goal,list(modes.values()),tools,per_tool=12)
    for cost,j,t,seed in ranked:
        counts['seed']+=1
        arm=tools[t]
        def gap(q):return check(t,tuple(q))
        x=follow_target(arm,seed,goal[j])
        if x is None or gap(x)<.001:continue
        counts['seed_clear']+=1
        nodes=follow_seed(arm,goal,dict(goal=j,q=x),gap,clearance_cap=.0012)
        if nodes['failed'] is not None:continue
        counts['followed']+=1
        trace=dict(source_u=nodes['u'],q7=nodes['q7'])
        row=dict(task=k,robot=r,tool=t,process=trace)
        options=list(branch_options(modes.values(),row,arm,a.speeds,limit=15))
        for (start,end,prop),feat in layers.joins(options,goal,arm,a.speeds):
            if not all(gap(start+f*(end-start))>=.001 for f in (.5,.85,.15,.96,.03,.25,.75)):
                counts['blocked']+=1
                layers.observe('recovery',feat,False)
                continue
            counts['checked']+=1
            v=recover_trip(k,goal,parked,arm,
                dict(robot=r,tool=t,bridges=[prop['bridge']]),gap,
                lambda u,v,on:a.edge(r,t,tuple(u),tuple(v),on),
                anchors=0,process_hint=prop['process'],clearance_cap=.0012)
            counts[v['stage']]+=1
            if v['stage']=='refine':break
            layers.observe('recovery',feat,v['stage']=='static_pass')
            if v['stage']=='static_pass':
                return dict(robot=r,proposal=prop,trip=v['trip'],seed_distance_m=float(cost))
            if counts['checked']>=6:return

def extend_pending(a,choices,proposals,found,notify):
    pending=set(a.curves)-{k for tasks in found.values() for k in tasks}
    for k in sorted(pending,key=lambda key:(-len(choices[key]),key)):
        for r,*_ in choices[k]:
            if not proposals[r]:continue
            counts=Counter()
            hit=growth(a,r,k,proposals[r],a.learning,counts)
            if hit:
                found[r][k]=hit['trip']
                proposals[r][k]=hit['proposal']
            notify(k,r,dict(counts))
            if hit:break
    a.learning.fit('recovery')
