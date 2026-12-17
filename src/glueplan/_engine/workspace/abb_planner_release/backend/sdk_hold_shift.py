"""Generate local timing proposals by moving delay between existing gun-off holds."""
from collections import namedtuple
from copy import deepcopy
from math import floor, isclose, isfinite

_Hold = namedtuple('_Hold', 'owner index begin end seconds')


def _hold(start, end, owners):
    owner = start.get('air_owner_id')
    index = start.get('air_source_node_index')
    if (owner not in owners or index is None or owner != end.get('air_owner_id') or
            index != end.get('air_source_node_index') or
            start.get('glue_on', False) is not False or end.get('glue_on', False) is not False or
            start.get('q7') != end.get('q7') or start.get('tool_symbol') != end.get('tool_symbol')):
        return None
    values = owners[owner]
    key = str(index) if str(index) in values else index
    seconds = values.get(key, 0.)
    begin, finish = start['time_s'], end['time_s']
    if (seconds > 0. and isfinite(seconds) and finish > begin and
            isclose(finish-begin, seconds, rel_tol=0., abs_tol=1e-9)):
        return _Hold(owner, key, begin, finish, seconds)


def _neighbors(events, owners):
    previous = start = None
    for event in events:
        code = event.get('event_code')
        if code == 'WAIT_START':
            if start is not None:
                previous = None
            start = event
        elif code == 'WAIT_END':
            current = _hold(start, event, owners) if start is not None else None
            if (previous and current and previous.end <= current.begin and
                    (previous.owner, previous.index) != (current.owner, current.index)):
                yield previous, current
            # A missing or non-air hold must not be moved as a side effect.
            previous, start = current, None


def hold_shifts(nodes, waits, witness, *, step_s=.025, radius_s=.5):
    """Move a bounded grid amount between two adjacent, already applied waits.

    Positive delta delays the intervening motion. The initial release, motion
    durations and the end of the second hold stay fixed. The caller must check
    the retimed poses against all other arms before accepting any proposal.
    """
    if not (isfinite(step_s) and step_s > 0. and isfinite(radius_s) and radius_s >= 0.):
        raise ValueError('Expected a positive finite step and a nonnegative finite radius')
    time = witness['time_s']
    proposals = []
    for robot in dict.fromkeys((witness['robot_a'], witness['robot_b'])):
        if not waits.get(robot):
            continue
        for first, second in _neighbors(nodes.get(robot, ()), waits[robot]):
            if not first.begin <= time <= second.end:
                continue
            for sign, donor in ((-1, first), (1, second)):
                steps = floor(min(radius_s, donor.seconds) / step_s + 1e-12)
                for k in range(1, steps+1):
                    amount = k*step_s
                    if isclose(amount, donor.seconds, rel_tol=1e-14, abs_tol=1e-14):
                        amount = donor.seconds
                    delta = sign*amount
                    # The robot is still at the same pose on both boundaries
                    # of a hold. A conflict inside a hold must leave it entirely.
                    if time <= first.end and first.end+delta >= time-1e-12:
                        continue
                    if time >= second.begin and second.begin+delta <= time+1e-12:
                        continue
                    changed = deepcopy(waits)
                    for hold, value in ((first, first.seconds+delta), (second, second.seconds-delta)):
                        values = changed[robot][hold.owner]
                        if value > 0.:
                            values[hold.index] = value
                        else:
                            del values[hold.index]
                            if not values:
                                del changed[robot][hold.owner]
                    proposals.append(dict(robot_id=robot,delta_s=delta,air_node_waits_s=changed,
                                          begin_s=first.begin,end_s=second.end,
                                          first_owner=first.owner,first_index=int(first.index),
                                          second_owner=second.owner,second_index=int(second.index)))
    return sorted(proposals, key=lambda p:(abs(p['delta_s']),p['robot_id'],p['begin_s'],p['delta_s']))
