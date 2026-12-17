"""Join two candidate histories at an identical completed bead."""
from .window_schedule import _slice,_join
from .insertions import _check_clock


def extend_tail(paths, proposals):
    """Append new work following a shared terminal bead, before returning home.

    Each proposal must come from the same registered station. Only the
    retained prefix and newly selected suffix are used. Callers must check
    the changed transfers and the common clock before accepting any result.
    """
    def beads(p):
        return [e for e in p['events'] if e['phase']=='glue']
    covered={e['task'] for p in paths.values() for e in beads(p)}
    out=dict(paths)
    changes=[]
    for r,p in paths.items():
        _check_clock(p)
        assigned=beads(p)
        if not assigned or r not in proposals:
            continue
        tail=proposals[r]
        _check_clock(tail)
        last=assigned[-1]
        options=beads(tail)
        for j,e in enumerate(options[:-1]):
            if (e['task'],e['tool'])!=(last['task'],last['tool']):
                continue
            new=[x['task']for x in options[j+1:]]
            if covered.intersection(new) or len(new)!=len(set(new)):
                continue
            original=p['q7'][p['time_s'].index(last['end'])]
            candidate=tail['q7'][tail['time_s'].index(e['end'])]
            if tuple(original)!=tuple(candidate) or tuple(p['q7'][-1])!=tuple(tail['q7'][-1]):
                continue
            prefix=_slice(p,0.,last['end'])
            suffix=_slice(tail,e['end'],tail['time_s'][-1])
            out[r]=_join([prefix,suffix])
            covered.update(new)
            changes.append(dict(robot=r,after=last['task'],added=new,start=last['end']))
            break
    return dict(paths=out,changes=changes,joint_verified=False)
