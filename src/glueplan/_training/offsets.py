"""Rigid-chain launch-time reference. Only shift complete qualified motion chains."""
from itertools import combinations
from math import ceil
import numpy as np
from ortools.sat.python import cp_model
from glueplan.fleet_launch import delayed
from glueplan.fleet_repair import check_peers
from glueplan.insertions import _check_clock


def sample(path,r,dt,pose):
    times=path['time_s']
    t=np.arange(0.,times[-1],dt)
    q=np.array([np.interp(t,times,c)for c in np.asarray(path['q7']).T]).T
    return [pose(r,x)for x in q]+[pose(r,np.array(path['q7'][-1]))]


def releases(paths,pose,distance,*,step_s=5.,subdivisions=16,probe=None,
             attempts=120,notify=None):
    if not paths or not step_s>0 or subdivisions<1 or not isinstance(subdivisions,int):
        raise ValueError('Need input chains and positive launch steps')
    for path in paths.values():
        _check_clock(path)
        if not np.array_equal(path['q7'][0],path['q7'][-1]):
            raise ValueError('Closed chains only')
    ms=round(1000*step_s)
    if ms<=0 or abs(1000*step_s-ms)>1.e-7:raise ValueError('Use millisecond steps')
    coord,clear=probe or (pose,distance)
    lengths={r:ceil(p['time_s'][-1]/step_s)for r,p in paths.items()}
    n=sum(lengths.values())
    cp=cp_model.CpModel()
    start={r:cp.new_int_var(0,n,'start_'+str(r))for r in paths}
    end=cp.new_int_var(0,n*ms,'last_ms')
    for r,x in start.items():cp.add(end>=ms*x+ceil(1000*paths[r]['time_s'][-1]))
    cp.minimize((n*len(paths)+1)*end+sum(start.values()))
    def violated(a,b,shift):
        lo=min(shift,0)
        hi=max(len(a),len(b)+shift)
        for i in range(lo,hi):
            x=a[i] if 0<=i<len(a)else a[0]
            j=i-shift
            y=b[j] if 0<=j<len(b)else b[0]
            if clear(x,y)<.007:return True
        return False
    stats=[]
    for r,s in combinations(paths,2):
        a,b=[sample(paths[k],k,step_s/subdivisions,coord) for k in (r,s)]
        valid=[k for k in range(-lengths[s],lengths[r]+1)
               if not violated(a,b,k*subdivisions)]
        del a,b
        if not valid:return
        intervals=[[k,k]for k in valid]
        if valid[0]==-lengths[s]:intervals[0][0]=-n
        if valid[-1]==lengths[r]:intervals[-1][1]=n
        cp.add_linear_expression_in_domain(start[s]-start[r],cp_model.Domain.from_intervals(intervals))
        stats.append(dict(pair=[r,s],allowed=len(valid),tested=lengths[s]+lengths[r]+1))
        if notify:notify(stats[-1])
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    cuts=[]
    for j in range(attempts):
        status=solver.solve(cp)
        if status!=cp_model.OPTIMAL:return
        ticks={r:solver.value(t)for r,t in start.items()}
        result={r:delayed(p,step_s*ticks[r])for r,p in paths.items()}
        review=check_peers(result,pose,distance,step=.005)
        if review['passed']:
            return dict(paths=result,report=review,starts={r:t*step_s for r,t in ticks.items()},
                        rounds=j+1,excluded=cuts,screen=stats,step_s=step_s,subdivisions=subdivisions)
        r,s=review['pair']
        shift=ticks[s]-ticks[r]
        cp.add(start[s]-start[r]!=shift)
        cuts.append(dict(pair=[r,s],ticks=shift,time_s=review['time_s'],gap_m=review['gap_m']))
        if notify:notify(cuts[-1])
