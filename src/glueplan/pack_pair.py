"""Pack two consecutive strokes into a common dispensing window."""
from .insertions import _check_clock


def pack_pair(path, first, second, start, duration):
    """Move discretionary stationary slack to immediately after the second bead.

    Only air edges between the beads may be retimed. The timing callback
    returns certified durations. Restore the original clock before proceeding.
    """
    _check_clock(path)
    t,q,es=path['time_s'],path['q7'],path['events']
    if not 0<first<second<len(es) or any(es[k]['phase']!='glue' for k in (first,second)):
        raise ValueError('Expected two ordered strokes')
    if es[first-1]['phase']!='wait' or not es[first-1]['start']<start<=es[first]['start']:
        return None
    idx={v:i for i,v in enumerate(t)}
    for e in es[first-1:second]:
        if e['phase']=='wait':
            a,b=idx[e['start']],idx[e['end']]
            if any(v!=q[a] for v in q[a:b+1]):raise ValueError('Moving wait')
    cut=idx[es[first-1]['start']]
    times=t[:cut+1]+[start]
    states=q[:cut+1]+[q[cut]]
    events=es[:first-1]+[dict(es[first-1],end=start)]
    for k in range(first,second+1):
        e=es[k]
        if e['phase']=='wait':continue
        if k not in (first,second) and e['phase'] not in ('air','exit','enter'):return None
        begin=times[-1]
        for i in range(idx[e['start']],idx[e['end']]):
            dt=t[i+1]-t[i]
            if e['phase']!='glue':
                dt=duration(e['tool'],q[i],q[i+1],dt)
            times.append(times[-1]+dt)
            states.append(q[i+1])
        events.append(dict(e,start=begin,end=times[-1]))
    restore=es[second]['end']
    if times[-1]>=restore:return None
    events.append(dict(es[second],start=times[-1],phase='wait',task=None))
    j=idx[restore]
    result=dict(path,time_s=times+t[j:],q7=states+q[j:],events=events+es[second+1:])
    _check_clock(result)
    return result
