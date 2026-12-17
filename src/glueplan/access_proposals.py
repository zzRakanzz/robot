"""Propose approaches from this batch's valve-off commands before extending a stroke."""
import numpy as np
from .rail_seeds import follow_target


def access_candidates(paths, curves, arms, speeds, *, limit=8, retain_distant=False, allowed_owners=None):
    """Order local IK solutions by time to leave and regain a dry anchor.

    The first displacement uses registered rail bounds. A second IK seed
    keeps the original carriage position, avoiding unnecessary rail motion.
    These proposals require both full trip and common-time review.
    """
    from .route_recovery import recovery_seeds
    rates=np.asarray(speeds,float)
    if rates.shape!=(7,) or not np.isfinite(rates).all() or np.any(rates<=0):
        raise ValueError('Seven positive axis speeds required')
    pools=recovery_seeds(paths,curves,arms,travel_weight=.45,limit=3,nearest_if_empty=retain_distant,
                         allowed_owners=allowed_owners)
    for task,pool in pools.items():
        further=[v for v in pool if v.get('distant')]
        pool=[v for v in pool if not v.get('distant')]
        options=[]
        # Keep the best initial seed of each represented arm. Otherwise
        # many small variations of one wrist can fill the entire shortlist.
        selected=pool[:limit]
        represented={v['robot'] for v in selected}
        for seed in pool[limit:]:
            if seed['robot'] not in represented:
                represented.add(seed['robot'])
                selected.append(seed)
        for seed in selected+further:
            r,t=seed['robot'],seed['tool']
            anchor=np.asarray(paths[r]['q7'][seed['index']],float)
            target=curves[task][seed['goal']]
            for initial in (anchor,seed['q']):
                q=follow_target(arms[r,t],initial,target)
                if q is None:continue
                travel=np.abs(q-anchor)
                if any(r==v['robot'] and t==v['tool'] and seed['index']==v['index']
                       and seed['goal']==v['goal'] and np.linalg.norm(q-v['q'])<.01 for v in options):
                    continue
                options.append(dict(seed,q=q.tolist(),approach_bound_s=float(np.max(travel/rates))))
        options.sort(key=lambda v:v['approach_bound_s'])
        remote=[v for v in options if v.get('distant')]
        options=[v for v in options if not v.get('distant')]
        if not options:
            yield task,remote
            continue
        clock=max(p['time_s'][-1] for p in paths.values())
        short=options[0]
        def priority(v):
            bound=v['approach_bound_s']
            finish=paths[v['robot']]['time_s'][-1]+2*bound
            return max(clock,finish),bound
        first={}
        for v in options:first.setdefault(v['robot'],v)
        best=min(first.values(),key=priority)
        ordered=[best]
        if best is not short:ordered.append(short)
        ordered.extend(v for v in sorted(first.values(),key=priority) if v is not best and v is not short)
        ordered.extend(v for v in options if v is not first[v['robot']])
        yield task,ordered[:limit]+[v for v in remote if v['robot'] not in first]


def approach_order(paths,curves,arms,speeds,rounds,*,reserve=None,allowed_owners=None):
    """Keep the order tied to the initial launch, including on resume."""
    if speeds is None or not curves or not rounds:return
    pools={}
    for task,options in access_candidates(paths,curves,arms,speeds,limit=12,
                                          retain_distant=reserve is not None,allowed_owners=allowed_owners):
        pools[task]=[v for v in options if not v.get('distant')]
        if reserve is not None:
            taken=set()
            for v in options:
                pair=(v['robot'],v['tool'])
                if v.get('distant') and pair not in taken:
                    taken.add(pair)
                    reserve.append(dict(task=task,robot=pair[0],tool=pair[1],
                                        mode_id=f'distant/{len(taken)}/{task}',access_seed=v))
    for rank in range(rounds):
        choices=[(v[rank]['approach_bound_s'],task,v[rank]) for task,v in pools.items()
                 if rank<len(v)]
        for bound,task,seed in sorted(choices):
            yield dict(task=task,robot=seed['robot'],tool=seed['tool'],
                       mode_id=f'access/{rank}/{task}',access_seed=seed)


def new_air_entries(paths,curves,arms,speeds,known,wave,limit,*,allowed_owners=None):
    """Extend this run's search frontier from newly reachable dry anchors.

    Preserve the anchor position rather than its index. An intervening
    accepted trip can change indices on this arm. The new IK posture still
    has to pass entry, process, exit and common-time checks.
    """
    if not curves or speeds is None or limit<=0:return []
    older={r:set(map(tuple,p['q7'])) for r,p in known.items()}
    choices=[]
    for task,pool in access_candidates(paths,curves,arms,speeds,limit=12,allowed_owners=allowed_owners):
        taken=0
        for rank,seed in enumerate(pool):
            r=seed['robot']
            anchor=paths[r]['q7'][seed['index']]
            if tuple(anchor) in older[r]:continue
            choices.append(dict(task=task,robot=r,tool=seed['tool'],anchor_q=list(anchor),
                                mode_id=f'extension/{wave}/{rank}/{task}',access_seed=seed))
            taken+=1
            if taken>=limit:break
    return sorted(choices,key=lambda x:(x['access_seed']['approach_bound_s'],x['task']))


def queue_obstructed(frontier,item):
    """Keep one short approach for each blocked stroke, arm and outlet."""
    if item.get('blocked_retry') or item.get('endpoint_retry'):return
    alternatives=frontier.setdefault('indirect',[])
    key=('task','robot','tool')
    for i,old in enumerate(alternatives):
        if all(item[k]==old[k] for k in key):
            if item['access_seed']['approach_bound_s']<old['access_seed']['approach_bound_s']:
                alternatives[i]=dict(item,blocked_retry=True)
            return
    alternatives.append(dict(item,blocked_retry=True))


def extension_passes(current,pending,arms,speeds,frontier,limit,*,allowed_owners=None):
    """Feed newly joined dry motions into the next wave of local proposals.

    current() returns the latest peer-checked clock. Keep the queue order
    fixed within each wave, including deferred endpoint retries. The caller
    uses its projection cursor to skip committed work after a restart.
    """
    if speeds is None:return
    queue=frontier['queue']
    index=0
    while True:
        while index<len(queue):
            item=queue[index]
            index+=1
            if allowed_owners is None or item['robot'] in allowed_owners[item['task']]:
                yield item
        if frontier['done']:return
        added=set(frontier['before']).difference(pending)
        if not added or not pending or frontier['wave']>=limit:
            # Drain direct and endpoint attempts first. The queue is stored
            # with the same cursor as the rest of the projection search.
            if pending and frontier.get('indirect'):
                queue.extend(sorted((v for v in frontier.pop('indirect') if v['task'] in pending),
                                    key=lambda v:v['access_seed']['approach_bound_s']))
                continue
            frontier['done']=True
            return
        paths=current()
        known={}
        for r,path in paths.items():
            idx={t:i for i,t in enumerate(path['time_s'])}
            old=[]
            for event in path['events']:
                if event.get('task') not in added:
                    old.extend(path['q7'][idx[event['start']]:idx[event['end']]+1])
            known[r]={'q7':old}
        frontier['wave']+=1
        frontier['before']=sorted(pending)
        queue.extend(new_air_entries(paths,pending,arms,speeds,known,frontier['wave'],limit,
                                     allowed_owners=allowed_owners))


def approach_trip(original,path,curve,arm,item,check,duration,cap,*,repair=False,on_trace=None):
    from .route_recovery import probe_entry,recover_trip
    seed=item['access_seed']
    # Other accepted excursions can move the index but not the original
    # anchor. Restrict the new index to gun-off intervals.
    q=item['anchor_q'] if 'anchor_q' in item else original['q7'][seed['index']]
    intervals=[(e['start'],e['end']) for e in path['events'] if e['phase'] in ('air','enter','exit')]
    anchor=next((i for i,(s,v) in enumerate(zip(path['time_s'],path['q7']))
                 if np.array_equal(v,q) and any(a<=s<=b for a,b in intervals)),None)
    if anchor is None:
        from .insertions import unassigned_park
        if unassigned_park(path) and np.array_equal(path['q7'][0],q):anchor=0
    if anchor is None:return dict(stage='no_air_anchor')
    hit=probe_entry(path,arm,curve,dict(seed,index=anchor),check)
    if seed.get('distant') and hit['stage']=='blocked' and hit['fraction']<1.:
        # The goal passed, only the direct chord failed. Try a different
        # dry anchor and staged rail, shoulder and wrist motion.
        return recover_trip(item['task'],curve,path,arm,dict(seed,index=anchor),check,duration,
                            anchors=3,staged_anchors=2,on_trace=on_trace,clearance_cap=cap)
    if repair and hit['stage']=='endpoint':
        # A long direct endpoint projection can fail while a sequence of
        # small changes along the actual curve remains feasible.
        hit=dict(stage='candidate',seed=dict(seed,index=anchor))
    elif repair and hit['stage']=='blocked':
        from .approach_seed import approach_seed
        hit=approach_seed(path,arm,curve,dict(seed,index=anchor),check)
    if hit['stage']!='candidate':return hit
    return recover_trip(item['task'],curve,path,arm,hit['seed'],check,duration,
                        anchors=1,on_trace=on_trace,clearance_cap=cap)
