"""Find closed task subsequences that fit before an arm's first departure."""


def initial_cycles(path):
    """Rank by tail reduction. Caller authorizes early departure and verifies motion.

    Requires a home-to-home path. Each proposal reuses a gun-off return and
    its reverse, preserving an entire group of beads in execution order.
    """
    T,Q,E=path['time_s'],path['q7'],path['events']
    if tuple(Q[0])!=tuple(Q[-1]):
        return []
    first=next((e['start'] for e in E if e['phase'] not in ('wait','hold')),0.)
    if first<=0 or any(tuple(q)!=tuple(Q[0]) for q in Q[:T.index(first)+1]):
        return []
    starts={e['start']:e for e in E}
    counts=[0]
    allowed=[]
    return_ok=[]
    for i,t in enumerate(T[:-1]):
        if t in starts:
            e=starts[t]
        return_ok.append(e['phase'] in ('air','enter','exit'))
        allowed.append(return_ok[-1] or t==e['start'])
        counts.append(counts[-1]+int(e['phase']=='glue' and t==e['start']))
    locations={}
    for i,q in enumerate(Q[:-1]):
        if T[i]>=first and allowed[i]:
            locations.setdefault(tuple(q),[]).append(i)
    proposals=[]
    for k in range(len(T)-2,-1,-1):
        if not return_ok[k]:
            break
        if not allowed[k]:
            continue
        travel=T[-1]-T[k]
        visits=locations.get(tuple(Q[k]),[])
        for pos,i in enumerate(visits):
            for j in visits[pos+1:]:
                if j>k or counts[j]==counts[i]:
                    continue
                duration=T[j]-T[i]
                idle=first-duration-2*travel
                if idle>=0 and not any(e['phase'] in ('wait','hold') and e['end']>T[i]
                                       and e['start']<T[j] for e in E):
                    proposals.append(dict(begin=i,end=j,return_start=k,departure=T.index(first),
                                          gain_s=duration,idle_s=idle,tasks=counts[j]-counts[i]))
    return sorted(proposals,key=lambda p:(-p['gain_s'], -p['idle_s']))
