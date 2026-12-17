"""Build per-arm candidate clocks from one planner run, before peer checks."""
from .insertions import _check_clock
import numpy as np


def candidate_chains(master, modes, transfers, initial, *, idle_horizon=None):
    """Preserve all outlet changes. Never upgrade retained geometry evidence."""
    lookup = {x['mode_id']:x for x in modes}
    air = {x['proposal_id']:x for x in transfers}
    exits = {x['robot_id']:x for x in master['pending_final_exits']}
    paths, pending, seen = {}, [], set()
    selections = []
    if set(master['robot_chains'])!=set(initial):
        raise ValueError('Include all registered robots')
    for r,chain in master['robot_chains'].items():
        q = [initial[r]]
        times = [0.]
        events = []
        def append(path, task, phase, tool):
            x,t = path['q7'],path['time_s']
            if len(x)!=len(t) or len(t)<2 or t[0]!=0 or not np.all(np.diff(t)>0):
                raise ValueError('Invalid segment clock')
            if not np.isfinite(x).all() or not np.allclose(x[0],q[-1],atol=1e-10,rtol=0):
                raise ValueError('Discontinuous segment')
            tools = [tool]*len(t)
            if phase!='glue':
                if path['robot_id']!=r or len(path['glue_on'])!=len(t) or any(path['glue_on']):
                    raise ValueError('Invalid gun-off transfer')
                if not path['current_connection_verified']:
                    pending.append(path['proposal_id'])
                tools = path['tool_symbols']
                if len(tools)!=len(t):
                    raise ValueError('Missing outlet information')
                for change in path['nozzle_selection_events']:
                    when = change['time_s']
                    if change['gun_on'] or when not in t or not np.allclose(
                            change['q7'],x[t.index(when)],atol=1e-10,rtol=0):
                        raise ValueError('Invalid outlet selection')
                    selections.append(dict(change,robot_id=r,proposal_id=path['proposal_id'],
                                           time_s=times[-1]+when))
            start = times[-1]
            times.extend(start+v for v in t[1:])
            q.extend(x[1:])
            a = 0
            for b in range(1,len(t)):
                if b==len(t)-1 or tools[b]!=tools[a]:
                    events.append(dict(task=task,phase=phase,tool=tools[a],
                                       start=start+t[a],end=start+t[b]))
                    a=b
        for op in chain:
            task = op['task_id']
            mode = lookup[op['mode_id']]
            if (mode['robot_id']!=r or mode['task_id']!=task or task in seen
                or not mode['current_numeric_pass'] or not mode['body_self_verified']):
                raise ValueError('Unqualified or duplicate task')
            seen.add(task)
            append(air[op['transfer']['path_id']],task,'air',None)
            append(mode['process'],task,'glue',mode['tool_symbol'])
        if chain:
            append(air[exits[r]['path_id']],chain[-1]['task_id'],'exit',None)
            if not np.allclose(q[-1],initial[r],atol=1e-10,rtol=0):
                raise ValueError('Missing return to initial pose')
        else:
            continue
        paths[r] = dict(time_s=times,q7=q,events=events)
        _check_clock(paths[r])
    if not paths and (idle_horizon is None or not np.isfinite(idle_horizon)
                      or idle_horizon<=0 or transfers or modes):
        raise ValueError('No allocated motion')
    horizon=max((p['time_s'][-1] for p in paths.values()),default=idle_horizon)
    for r in initial:
        if r not in paths:
            paths[r]=dict(time_s=[0.,horizon],q7=[initial[r],initial[r]],
                          events=[dict(task=None,phase='hold',tool=None,start=0.,end=horizon)])
    return dict(paths=paths,pending_connections=pending,joint_verified=False,
                source_selections=selections)
