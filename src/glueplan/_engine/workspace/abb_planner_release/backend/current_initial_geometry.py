"""Refresh initial-pose observations on an explicit planning continuation."""
from itertools import combinations
from pathlib import Path
from time import perf_counter
import json


def verify_initial_state(station,source=None,progress=lambda _:None):
    from schedule_current_execution import CurrentPairGeometry
    profile=station.scenario.profile
    robots=profile.to_dict()['robots']
    robot_count=len(robots);total=robot_count+robot_count*(robot_count-1)//2
    binding=dict(scenario_id=station.scenario.scenario_id,profile_id=profile.profile_id,
        physical_components=station.paper_physical_components,
        initial_states={r:dict(q7=list(profile.initial_q7(r)),tool_symbol=v['source_initial_tool_symbol'])
            for r,v in robots.items()})
    path=station.results_dir/'initial_geometry'/f'{station.scenario.scenario_id}.json'
    from source_contract import input_backend
    cached_path=path if path.exists()else input_backend()/'paper_algorithm_inputs'/'initial_geometry'/path.name
    def accept(receipt):
        station.scenario.initial_geometry_verified=receipt['passed']
        station.scenario.initial_evidence=receipt if receipt['passed'] else None
        station.park_valid=receipt['passed']
        station.park_receipt=receipt if receipt['passed'] else None
        station.scenario_initial_proof_id=station.scenario.scenario_id if receipt['passed'] else None
        for park in station.parks.values():park['geometry_verified_for_current_initial']=receipt['passed']
        return receipt
    if cached_path.exists():
        old=json.loads(cached_path.read_text('utf-8'))
        if old.get('binding')==binding and old.get('passed') is True:
            return accept(dict(old,reused_same_initial_geometry=True,source_receipt_path=str(cached_path)))
    if source is None:
        from paper_cooperative_runtime import StationGeometrySource
        source=StationGeometrySource(station,progress)
    start=perf_counter();observations={};pairs=[]
    for index,(rid,state) in enumerate(binding['initial_states'].items(),1):
        q=state['q7'];arm=source.arm(rid,state['tool_symbol'])
        lo,hi=profile.rail_interval(rid)
        within=lo<=q[0]<=hi and all(a<=x<=b for x,(a,b) in zip(q[1:],arm.limits_rad))
        observed=source.check_static(rid,state['tool_symbol'],q)
        observations[rid]=dict(observed,within_limits=within,passed=within and observed['valid'])
        progress(dict(stage='current_initial_geometry',completed=index,total=total,
            message=f'按当前车身核验初态：{rid}'))
    oracle=CurrentPairGeometry(source,profile)
    for index,(a,b) in enumerate(combinations(sorted(robots),2),robot_count+1):
        answer=oracle(a,binding['initial_states'][a],b,binding['initial_states'][b])
        pairs.append(dict(robots=[a,b],answer=answer,passed=answer['status']=='clear'))
        progress(dict(stage='current_initial_geometry',completed=index,total=total,
            message=f'核验初态机器人净距：{a} / {b}'))
    receipt=dict(schema='current_initial_geometry/v1',binding=binding,
        passed=all(r['passed'] for r in observations.values()) and all(p['passed'] for p in pairs),
        observations=observations,pairs=pairs,body_shifts_m=[0.,-.001,.001],
        thresholds_m=dict(body=.001,self=.001,pair=.007),static_queries=len(observations),pair_queries=oracle.queries,
        wall_s=perf_counter()-start,scope='initial states only; no route or common-clock acceptance',
        complete_route_verified=False,reused_same_initial_geometry=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(receipt,ensure_ascii=False,separators=(',',':'),allow_nan=False),'utf-8')
    temporary.replace(path)
    return accept(receipt)
