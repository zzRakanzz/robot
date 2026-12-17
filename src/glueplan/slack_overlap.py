"""Public timing-slack proposal API."""
from ._engine.workspace.abb_planner_release.backend.sdk_slack_overlap import propose_slack_overlap_seeds,propose_joint_phase_seeds

def propose_shared_wait_seeds(chains, *, resolution_s=.25, reserve_s=.001):
    """Shorten different waits around a simultaneous dispensing interval.

    The same amount is removed per arm within a group. Unchanged moving
    edges retain their durations. Every proposal needs fresh peer checks.
    """
    from math import isfinite
    from itertools import product
    if not chains or not all(isfinite(v) and v>0 for v in (resolution_s,reserve_s)):
        raise ValueError('Expected chains and positive finite time parameters')
    changes={}
    for r,p in chains.items():
        T=p['time_s'];Q=p['q7']
        if not T or len(T)!=len(Q) or T[0]!=0 or not all(isfinite(t) for t in T) or any(x>=y for x,y in zip(T,T[1:])):
            raise ValueError('Invalid joint timeline')
        end=0.
        for e in p['events']:
            a,b=e['start'],e['end']
            if a!=end or b<=a:raise ValueError('Discontinuous phases')
            end=b
            if e['phase']=='glue':
                for t,k in ((a,1),(b,-1)):changes[t]=changes.get(t,0)+k
        if end!=T[-1]:raise ValueError('Incomplete phase timeline')
    count=0;last=0.;windows=[]
    for t,k in sorted(changes.items()):
        if count==len(chains) and t>last:windows.append((last,t))
        count+=k;last=t
    if not windows:return
    left=windows[0][0];right=windows[-1][1]
    for side in ('before','after'):
        choices=[]
        for r,p in chains.items():
            T=p['time_s'];Q=p['q7'];options=[]
            for e in p['events']:
                if e['phase'] not in ('wait','hold'):continue
                a,b=e['start'],e['end']
                if (b>left if side=='before' else a<right):continue
                i,j=T.index(a),T.index(b)
                if any(tuple(q)!=tuple(Q[i]) for q in Q[i+1:j+1]):raise ValueError('Moving wait interval')
                if b-a>reserve_s:options.append((a,b))
            if not options:break
            choices.append(options)
        if len(choices)!=len(chains):continue
        for options in choices:options.sort(key=lambda ab:ab[0]-ab[1])
        groups=product(*choices)
        for spans in groups:
            amount=min(b-a for a,b in spans)-reserve_s
            while amount>1.e-8:
                result={}
                for (r,p),(a,b) in zip(chains.items(),spans):
                    def move(t):
                        return t if t<=a else t-amount if t>=b else t-amount*((t-a)/(b-a))
                    result[r]=dict(q7=[list(q) for q in p["q7"]],time_s=[move(t) for t in p['time_s']],
                        events=[dict(e,start=move(e['start']),end=move(e['end'])) for e in p['events']])
                yield result,dict(side=side,saved_s=amount,wait_windows=dict(zip(chains,spans)),peer_time_verified=False)
                amount-=resolution_s
