"""Accept a group of recovered excursions only on a common clock."""
from collections import Counter
from glueplan.fleet_launch import reserve_chains, delayed
from glueplan.fleet_repair import check_peers
from glueplan.window_schedule import _join
from passage import shared_passage, retime_passage


def add_excursions(base, trips, pose, distance, *, probe=None, movable=None):
    """Keep the old job sequence and place the new shared excursions first."""
    remaining = set(base['pending'])
    prepared = {}
    selections = {}
    for robot, group in trips.items():
        if not group:
            continue
        path, info = shared_passage(group)
        if path['q7'][0] != base['paths'][robot]['q7'][0]:
            raise ValueError("Excursion starts away from current station park")
        for k in info['order']:
            if k not in remaining:
                raise ValueError('Expected uncovered task')
            remaining.remove(k)
        prepared[robot] = path
        selections[robot] = info
    if not prepared:
        return
    block = reserve_chains(dict(paths=prepared,source_selections=[],pending_connections=[]),
                           pose, distance, step_s=.5, max_trials=400)
    if not block['joint_verified']:
        return
    end = block['report']['makespan_s']
    paths = {}
    for r,p in base['paths'].items():
        if r in prepared:
            prefix = block['paths'][r]
            paths[r] = _join([prefix, delayed(p,max(0., end-prefix['time_s'][-1]))])
        else:
            paths[r] = delayed(p,end)
    report = check_peers(paths,pose,distance,step=.025)
    if not report['passed']:
        return
    result = dict(paths=paths, report=report, pending=sorted(remaining),
                  added=selections, starts=block['starts'])
    if movable is not None:
        result=retime_passage(result,movable(paths),pose,distance,probe=probe)
    def timeline(fleet):
        return Counter((r,e['task'],e['tool']) for r,p in fleet.items()
                       for e in p['events'] if e['phase']=='glue')
    if timeline(result['paths']) != timeline(base['paths'])+timeline(prepared):
        raise ValueError('Changed task identity')
    return result
