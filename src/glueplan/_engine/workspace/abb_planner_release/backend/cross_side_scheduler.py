"""Deterministic dispatch over qualified seven-axis cycles with a replaceable geometry oracle."""
from collections import Counter, defaultdict
from math import isfinite

ROBOTS=('R11','R12','R21','R22')

def mode_key(c):
    return '/'.join((c['seam'],c['robot'],c['port']))

def clash_key(c,start,prior,old):
    return '|'.join((mode_key(c),mode_key(prior),float(start-old).hex()))

def choose_schedule(pool,variant,clashes):
    """Prioritize constrained tasks; minimize projected makespan, then added air time per insertion."""
    if variant not in ('same_side','reservation','cross_side','rail_aware'):raise ValueError('未知协同策略')
    grouped=defaultdict(list);seen=set()
    values=(c for modes in pool.values() for c in modes) if isinstance(pool,dict) else iter(pool)
    for c in values:
        key=mode_key(c)
        if (key in seen or c['robot'] not in ROBOTS or not isfinite(c['duration']) or not isfinite(c['glue_s'])
            or not 0<c['glue_s']<=c['duration']+1e-8):
            raise ValueError('无效或重复的整段工艺候选')
        seen.add(key)
        if variant!='same_side' or c['target_side'] in ('center',c['robot_side']):
            grouped[c['seam']].append(c)
    jobs=[];finish=dict.fromkeys(ROBOTS,0.);waiting=Counter();feedback=[]
    order=sorted(grouped,key=lambda s:(len({c['robot'] for c in grouped[s]}),-min(c['duration'] for c in grouped[s]),s))
    for sid in order:
        last=max(finish.values());best=None
        choices=sorted(grouped[sid],key=lambda c:(max(last,finish[c['robot']]+c['duration']),finish[c['robot']],c['duration'],c['robot'],c['port']))
        for c in choices:
            rid=c['robot'];duration=c['duration'];start=finish[rid]
            while best is None or max(last,start+duration)<=best[0][0]+1e-9:
                blocked=None
                for old,prior in reversed(jobs):
                    if prior['robot']==rid or min(old+prior['duration'],start+duration)-max(old,start)<1e-9:continue
                    if clashes(c,start,prior,old,variant):
                        blocked=(old,prior);break
                if blocked is None:
                    air=c['air_m'] if 'air_m' in c else duration-c['glue_s']
                    if not isfinite(air) or air < -1e-8:raise ValueError('无效空程代价')
                    rank=(max(last,start+duration),air,start+duration,rid,c['port'])
                    if best is None or rank<best[0]:best=(rank,start,c)
                    break
                old,prior=blocked
                feedback.append(dict(seam=sid,robot=rid,previous_start_s=start,conflict_seam=prior['seam'],conflict_robot=prior['robot']))
                start=old+prior['duration']
        if best is None:raise ValueError('合格候选没有可接入的时间窗')
        _,start,c=best;rid=c['robot'];waiting[rid]+=start-finish[rid];finish[rid]=start+c['duration'];jobs.append((start,c))
    return jobs,dict(waiting),feedback
