"""Place a statically qualified closed trip in a current command timeline."""
from bisect import bisect_left
from math import isfinite


def unassigned_park(path):
    """A whole-horizon placeholder for a robot with no work, never an inter-task wait."""
    events=path['events']
    if len(events)!=1 or len(path['q7'])!=2:
        return False
    e=events[0]
    return (e['phase']=='hold' and e.get('task') is None and e.get('tool') is None
            and e['start']==0 and e['end']==path['time_s'][-1]
            and tuple(path['q7'][0])==tuple(path['q7'][1]))


def advance_stroke(path, event_index, anchor, qualified_duration, *, reviewed_q7=None):
    """Bring a whole later stroke forward to a dry node on the same arm.

    The caller selects a reorderable task. The callback must qualify the
    two new dry edges for the actual tool and return seconds or None.
    A re-solved stroke must already have passed the tool, speed and body
    checks at the original knot times. Keep the old trace as a dry transfer.
    Recheck the common clock next.
    """
    from .window_schedule import _slice, _join
    _check_clock(path)
    es=path['events']
    ts=path['time_s']
    if not 0<=event_index<len(es) or not 0<=anchor<len(ts):
        raise ValueError('Unknown stroke or anchor')
    e=es[event_index]
    if e['phase']!='glue' or ts[anchor]>=e['start'] or not any(
            v['phase'] in ('air','enter','exit') and v['start']<=ts[anchor]<=v['end']
            for v in es):
        raise ValueError('Select a dry node before the stroke')
    bead=_slice(path,e['start'],e['end'])
    if reviewed_q7 is not None:
        if len(reviewed_q7)!=len(bead['q7']):raise ValueError('Changed stroke sampling')
        bead['q7']=reviewed_q7
    root=path['q7'][anchor]
    legs=[]
    for phase,x,y in (('air',root,bead['q7'][0]),('exit',bead['q7'][-1],root)):
        dt=qualified_duration(e['tool'],x,y)
        if dt is None:return None
        if not isfinite(dt) or dt<=0:raise ValueError('Invalid connection duration')
        legs.append(dict(time_s=[0.,dt],q7=[x,y],
                         events=[dict(e,phase=phase,start=0.,end=dt)]))
    moved=list(es)
    moved[event_index]=dict(e,phase='air')
    trip=_join([legs[0],bead,legs[1]])
    return insert_trip(dict(path,events=moved),trip,anchor)


def _check_clock(path):
    t=path['time_s']
    events=path['events']
    if (not t or t[0]!=0 or len(t)!=len(path['q7']) or not events
            or not all(isfinite(v) for v in t) or any(a>=b for a,b in zip(t,t[1:]))):
        raise ValueError('Invalid command clock')
    nodes=set(t)
    end=0.
    for e in events:
        if e['start']!=end or e['end']<=end or e['end'] not in nodes:
            raise ValueError('Event does not align with command clock')
        end=e['end']
    if end!=t[-1]:
        raise ValueError('Missing terminal event')


def insert_trip(path, trip, anchor, *, waits=(), advance_s=0.):
    """Return a candidate clock for one arm; the caller must recheck all pairs.

    waits contains indices of discretionary stationary events. Use advance_s
    from the preceding wait and absorb the balance in the following wait.
    Never split an active bead. Knot indices keep commands and events aligned.
    """
    _check_clock(path)
    _check_clock(trip)
    t,q,events = path['time_s'],path['q7'],path['events']
    u,x,parts = trip['time_s'],trip['q7'],trip['events']
    if not 0 <= anchor < len(t) or tuple(x[0]) != tuple(q[anchor]) or tuple(x[-1])!=tuple(x[0]):
        raise ValueError('Mismatched anchor')
    if not (u[0]==0 and u[-1]>0 and 0<=advance_s and isfinite(advance_s)):
        raise ValueError('Invalid timing')
    phases=[e['phase'] for e in parts]
    if (len(parts)<3 or phases[0] not in ('air','enter') or phases[-1]!='exit'
            or phases[1]!='glue' or phases[-2]!='glue'
            or any(p not in ('air','glue') for p in phases[1:-1])
            or any(a==b=='glue' for a,b in zip(phases,phases[1:]))):
        raise ValueError('Expected an approach, complete beads separated by air and an exit')
    tasks=[e['task'] for e in parts if e['phase']=='glue']
    if len(tasks)!=len(set(tasks)) or any(e['phase']=='glue' and e['task'] in tasks for e in events):
        raise ValueError('Duplicate task')
    when = t[anchor]
    if unassigned_park(path) and anchor==0 and not advance_s and not waits:
        # The old horizon belongs to other arms. Retaining it here would
        # append a second idle cycle after the newly inserted first trip.
        from copy import deepcopy
        return deepcopy(trip)
    if not any(e['phase'] in ('air','enter','exit') and e['start']<=when<=e['end'] for e in events):
        raise ValueError('No air move at anchor')
    before = after = None
    for i in sorted(waits):
        if not 0<=i<len(events):
            raise ValueError('Unknown wait')
        e=events[i]
        if e['phase'] not in ('wait','hold'):
            raise ValueError('Only discretionary waits may be reduced')
        if e['end']<=when:
            before=i
        if e['start']>=when and after is None:
            after=i
    cuts={after:max(0.,u[-1]-advance_s), before:advance_s}
    if advance_s and (before is None or events[before]['end']-events[before]['start']<advance_s):
        raise ValueError('Insufficient advance time')
    # When the adjacent wait is longer than a whole trip, use its early
    # part and keep the remaining pause at the same anchor after the exit.
    if advance_s>u[-1] and (events[before]['end']!=when or events[before]['phase']!='wait'
                           or events[before].get('task') is not None):
        raise ValueError('An earlier slot requires an adjacent discretionary wait')
    clock=[0.]
    states=[q[0]]
    result=[]
    def append(a,b,src,coords,event,trim=0.):
        if a==b:
            return
        start=clock[-1]
        if trim:
            if any(tuple(v)!=tuple(coords[a]) for v in coords[a:b+1]):
                raise ValueError('Wait contains motion')
            seconds=src[b]-src[a]-trim
            if seconds<=1e-10:
                return
            clock.append(start+seconds)
            states.append(coords[b])
        else:
            clock.extend(start+(src[j]-src[a]) for j in range(a+1,b+1))
            states.extend(coords[a+1:b+1])
        result.append(dict(event,start=start,end=clock[-1]))
    inserted=False
    for i,e in enumerate(events):
        a,b=bisect_left(t,e['start']),bisect_left(t,e['end'])
        if a<=anchor<=b and not inserted and e['phase'] in ('air','enter','exit'):
            append(a,anchor,t,q,e)
            for part in parts:
                append(bisect_left(u,part['start']),bisect_left(u,part['end']),u,x,part)
            if advance_s>u[-1]+1.e-10:
                result.append(dict(events[before],start=clock[-1],end=when))
                clock.append(when)
                states.append(q[anchor])
            inserted=True
            a=anchor
        append(a,b,t,q,e,cuts.get(i,0.))
    candidate=dict(time_s=clock,q7=states,events=result)
    _check_clock(candidate)
    return candidate
