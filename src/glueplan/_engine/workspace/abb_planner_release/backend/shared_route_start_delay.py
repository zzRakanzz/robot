"""Finite initial-wait retiming of sealed complete common-clock routes.

No route, node or tool is optimized here. Geometry is never queried. Every
new clock requires a new six-pair gate; one fixed-clock conflict is not a route
or task exclusion. The finite delay grid is not a continuous global optimum.
"""
from bisect import bisect_right
from copy import deepcopy
from hashlib import sha256
import json
import math
import struct

from shared_rail_station_profile import ROBOTS,SharedRailStationProfile

POLICY='finite_initial_wait_complete_routes/v1'


class StartDelayError(ValueError):pass
def require(ok,message):
    if not ok:raise StartDelayError(message)
def finite(value):return type(value)in(int,float)and math.isfinite(value)
def fingerprint(value):return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')).hexdigest()
def qbits(q):
    require(len(q)==7 and all(finite(x)for x in q),'Finite original q7 required')
    return struct.pack('<7d',*q)


def _resolution(rows):
    for first,last in zip(rows,rows[1:]):
        require(0<last['time_s']-first['time_s']<=.025+1e-12,'Common clock exceeds25ms resolution')
        for rid in ROBOTS:
            delta=[abs(a-b)for a,b in zip(first['robots'][rid]['q7'],last['robots'][rid]['q7'])]
            require(delta[0]<=.004+1e-12 and max(delta[1:])<=.01+1e-12,'Common clock exceeds4mm/0.01rad resolution')


def _prepare(source_clock,profile,expected):
    require(type(profile)is SharedRailStationProfile,'Current shared rail profile required')
    source=deepcopy(source_clock);unsigned=dict(source);signature=unsigned.pop('clock_sha256',None)
    require(signature==expected==fingerprint(unsigned),'Sealed source clock identity differs')
    pd=profile.to_dict();payload=dict(pd);pid=payload.pop('profile_id')
    require(fingerprint(payload)==pid==profile.profile_id==source['profile_id'],'Current physical profile differs')
    require(source.get('schema')=='shared_route_master_common_clock/v1'
        and source.get('all_original_boundaries_included')is True and source.get('terminal_holds_included')is True,
        'Complete original clock/event/hold coverage required')
    rows=source['rows'];events=source['original_events'];times=[r['time_s']for r in rows]
    require(rows and events and source['original_event_count']==len(events)
        and finite(source['Cmax_s'])and 0<=source['Cmax_s']==times[-1]and times[0]==0.
        and all(finite(t)for t in times)and all(b>a for a,b in zip(times,times[1:])),
        'Finite strictly ordered common clock required')
    by_time={r['time_s']:r for r in rows};chains={r:[]for r in ROBOTS}
    for event in events:
        rid=event['robot_id'];require(rid in ROBOTS,'Unknown original event robot')
        t=event['time_s'];qbits(event['q7'])
        require(t in by_time and type(event['glue_on'])is bool and isinstance(event['tool_symbol'],str)
            and event['tool_symbol']and qbits(event['q7'])==qbits(by_time[t]['robots'][rid]['q7'])
            and event['tool_symbol']==by_time[t]['robots'][rid]['tool_symbol'],
            'Original event is missing or differs from source clock')
        previous=chains[rid][-1]if chains[rid]else None
        require(previous is None or t>=previous['time_s'],'Original command event order reversed')
        chains[rid].append(event)
    completion={};active=[];commands={}
    for rid in ROBOTS:
        require(chains[rid]and chains[rid][0]['time_s']==0.,'Four explicit initial command chains required')
        initial=profile.initial_q7(rid);tool=pd['robots'][rid]['source_initial_tool_symbol']
        require(qbits(chains[rid][0]['q7'])==qbits(initial)and qbits(chains[rid][-1]['q7'])==qbits(initial)
            and chains[rid][0]['tool_symbol']==chains[rid][-1]['tool_symbol']==tool
            and chains[rid][-1]['glue_on']is False,'Fixed initial/final state/tool/gun differs')
        completion[rid]=chains[rid][-1]['time_s']
        if any(e['glue_on']or e['phase']=='process'or qbits(e['q7'])!=qbits(initial)for e in chains[rid]):active.append(rid)
        for row in rows:
            require(set(row['robots'])==set(ROBOTS),'Four explicit states at every retained time required')
            state=row['robots'][rid];qbits(state['q7'])
            require(type(state['glue_on'])is bool and isinstance(state['tool_symbol'],str)and state['tool_symbol'],
                'Explicit original tool/gun state required')
            if row['time_s']>=completion[rid]:
                require(qbits(state['q7'])==qbits(initial)and state['tool_symbol']==tool and not state['glue_on'],
                    'Source terminal hold differs')
        commands[rid]=dict(q7=[r['robots'][rid]['q7']for r in rows],time_s=times)
    require(profile.check_trajectories(commands,require_initial=True)['kinematic_shared_rail_constraints_passed'],
        'Source shared-rail constraints failed')
    _resolution(rows)
    return source,pd,tuple(active),completion


def _delays(delays,active,maximum):
    require(finite(maximum)and maximum>=0,'Finite registered maximum delay required')
    require(isinstance(delays,dict)and set(delays)<=set(ROBOTS),'Only registered physical robot IDs may be delayed')
    result={r:0. for r in ROBOTS}
    for rid,value in delays.items():
        require(finite(value)and 0<=value<=maximum,'Delay must be finite, nonnegative and within registered range')
        require(rid in active or value==0,'Inactive arms cannot be turned into delayed motion candidates')
        result[rid]=float(value)
    return result


def _state(nodes,times,t):
    i=bisect_right(times,t)-1;require(i>=0,'Clock precedes explicit initial state')
    a=nodes[i];state=deepcopy(a['state'])
    if i<len(nodes)-1 and t!=times[i]:
        alpha=(t-times[i])/(times[i+1]-times[i])
        state['q7']=[x+alpha*(y-x)for x,y in zip(a['state']['q7'],nodes[i+1]['state']['q7'])]
    return state


def _candidate_id(source,profile_id,delays):
    return fingerprint(dict(schema=POLICY,source_clock_sha256=source['clock_sha256'],profile_id=profile_id,delays_s=delays))


def apply_start_delays(source_clock,profile,delays_s,*,expected_source_clock_sha256,
                       maximum_delay_s=8.,maximum_samples=1000000):
    """Translate each complete chain; add only initial wait and final hold.

    Original common samples during that arm's motion are retained exactly as
    representation nodes. Old terminal-hold samples are regenerated to the new
    Cmax, rather than being translated into an unnecessary extra makespan.
    """
    require(type(maximum_samples)is int and maximum_samples>=1,'Positive common sample limit required')
    source,pd,active,completion=_prepare(source_clock,profile,expected_source_clock_sha256)
    delays=_delays(delays_s,active,maximum_delay_s);finished={r:completion[r]+delays[r]for r in ROBOTS}
    cmax=max(finished.values())
    require(all(finite(t)for t in finished.values())and cmax<=max(0,maximum_samples-1)*.025+1e-12,
        'Common sample budget cannot cover the registered delayed horizon')
    nodes={};events=[];provenance=[]
    for rid in ROBOTS:
        initial=list(profile.initial_q7(rid));tool=pd['robots'][rid]['source_initial_tool_symbol'];delay=delays[rid]
        wait=dict(q7=initial,tool_symbol=tool,glue_on=False,owner_id='initial_wait:'+rid,phase='hold')
        nodes[rid]=([dict(time_s=0.,state=deepcopy(wait))]if delay>0 else[])
        if delay>0:
            for t,kind in ((0.,'initial_wait_start'),(delay,'initial_wait_end')):
                events.append(dict(robot_id=rid,time_s=t,**deepcopy(wait),original_node_index=None,retiming_event=kind))
        for row in source['rows']:
            if row['time_s']<=completion[rid]:
                nodes[rid].append(dict(time_s=row['time_s']+delay,state=deepcopy(row['robots'][rid])))
    for index,event in enumerate(source['original_events']):
        shifted=deepcopy(event);shifted['time_s']=event['time_s']+delays[event['robot_id']]
        provenance.append(dict(source_event_index=index,new_event_index=len(events),source_time_s=event['time_s'],new_time_s=shifted['time_s']))
        events.append(shifted)
    times={r:[n['time_s']for n in nodes[r]]for r in ROBOTS}
    boundaries=sorted({0.,cmax,*(e['time_s']for e in events),*(t for ts in times.values()for t in ts)})
    retained=[0.]
    for a,b in zip(boundaries,boundaries[1:]):
        count=max(1,math.ceil((b-a)/.025))
        for rid in ROBOTS:
            first=_state(nodes[rid],times[rid],a)['q7'];last=_state(nodes[rid],times[rid],b)['q7']
            count=max(count,math.ceil(abs(last[0]-first[0])/.004),*(math.ceil(abs(x-y)/.01)for x,y in zip(first[1:],last[1:])))
        require(len(retained)+count<=maximum_samples,'Common sample budget exceeded')
        retained.extend(a+(b-a)*i/count for i in range(1,count));retained.append(b)
    rows=[]
    for t in retained:
        states={rid:_state(nodes[rid],times[rid],t)for rid in ROBOTS}
        for rid in ROBOTS:
            if t>=finished[rid]:states[rid].update(phase='hold',glue_on=False)
        rows.append(dict(time_s=t,robots=states))
    if not any(delays.values()):
        # Identical physical sampling and event order for the zero-delay case.
        require(len(source['rows'])<=maximum_samples,'Common sample budget exceeded')
        rows=deepcopy(source['rows']);events=deepcopy(source['original_events'])
        provenance=[dict(source_event_index=i,new_event_index=i,source_time_s=e['time_s'],new_time_s=e['time_s'])for i,e in enumerate(events)]
    commands={r:dict(q7=[row['robots'][r]['q7']for row in rows],time_s=[row['time_s']for row in rows])for r in ROBOTS}
    _resolution(rows)
    rail=profile.check_trajectories(commands,require_initial=True)
    require(rail['kinematic_shared_rail_constraints_passed'],'Delayed shared-rail order/gap/range constraints failed')
    candidate=_candidate_id(source,profile.profile_id,delays)
    retiming=dict(schema=POLICY,source_clock_sha256=source['clock_sha256'],source_assignment_id=source['assignment_id'],
        source_command_clock_sha256=source['command_clock_sha256'],delays_s=delays,active_robots=list(active),
        maximum_registered_delay_s=float(maximum_delay_s),candidate_id=candidate,completion_times_s=finished,
        objectives=dict(Cmax_s=cmax,total_initial_wait_s=math.fsum(delays[r]for r in active)),
        route_nodes_tools_order_unchanged=True,relative_motion_clock_unchanged=True,only_initial_wait_added=True,
        source_pair_pass_inherited=False,requires_new_six_pair_verification=True,selection_scope='finite_registered_grid_or_explicit_delay; not continuous global optimum')
    assignment_id=fingerprint(dict(schema='initial_wait_derived_assignment/v1',retiming=retiming,profile_id=profile.profile_id))
    command_sha=fingerprint(dict(schema='initial_wait_command_clock/v1',profile_id=profile.profile_id,original_events=events,
        terminal_holds={r:dict(from_s=finished[r],until_s=cmax,q7=list(profile.initial_q7(r)),tool_symbol=pd['robots'][r]['source_initial_tool_symbol'])for r in ROBOTS}))
    output=dict(schema='shared_route_initial_wait_common_clock/v1',profile_id=profile.profile_id,
        request_sha256=fingerprint(dict(schema='initial_wait_clock_request/v1',source_request_sha256=source['request_sha256'],
            assignment_id=assignment_id,retiming=retiming)),assignment_id=assignment_id,command_clock_sha256=command_sha,
        Cmax_s=cmax,total_initial_wait_s=retiming['objectives']['total_initial_wait_s'],
        rows=rows,original_events=events,original_event_count=len(events),source_original_event_count=len(source['original_events']),
        original_event_provenance=provenance,all_original_boundaries_included=True,rail_check=rail,
        maximum_period_s=.025,maximum_joint_step_rad=.01,maximum_rail_step_m=.004,terminal_holds_included=True,
        retiming=retiming,accepted=False,joint_verified=False,physical_execution_authorized=False)
    output['clock_sha256']=fingerprint(output)
    return output


def enumerate_delay_candidates(source_clock,profile,*,expected_source_clock_sha256,
        active_robots=None,grid_s=.25,maximum_delay_s=8.,maximum_candidates=10000):
    """Two active arms: one starts at0; the other's delay lies on a finite grid."""
    source,_,actual,completion=_prepare(source_clock,profile,expected_source_clock_sha256)
    selected=actual if active_robots is None else tuple(active_robots)
    require(len(selected)==len(set(selected))==2 and set(selected)==set(actual),'Exactly the two actual active arm IDs required')
    require(finite(grid_s)and grid_s>0 and finite(maximum_delay_s)and maximum_delay_s>=0,'Finite positive grid/range required')
    require(type(maximum_candidates)is int and maximum_candidates>=1,'Positive candidate budget required')
    steps=math.floor(maximum_delay_s/grid_s+1e-12)
    require(1+2*steps<=maximum_candidates,'Registered finite candidate budget exceeded')
    candidates=[];seen=set()
    for rid in selected:
        for i in range(steps+1):
            delta=i*grid_s
            if delta>maximum_delay_s:continue
            delays=_delays({rid:delta},actual,maximum_delay_s);key=tuple(delays[r]for r in ROBOTS)
            if key in seen:continue
            seen.add(key);objective=dict(Cmax_s=max(completion[r]+delays[r]for r in ROBOTS),
                total_initial_wait_s=math.fsum(delays[r]for r in actual))
            candidates.append(dict(candidate_id=_candidate_id(source,profile.profile_id,delays),delays_s=delays,objectives=objective,
                Cmax_s=objective['Cmax_s'],total_initial_wait_s=objective['total_initial_wait_s'],
                status='unknown_requires_clock_and_geometry_checks',accepted=False,joint_verified=False))
    candidates.sort(key=lambda c:(c['objectives']['Cmax_s'],c['objectives']['total_initial_wait_s'],tuple(c['delays_s'][r]for r in ROBOTS)))
    return dict(schema='finite_initial_wait_candidates/v1',source_clock_sha256=source['clock_sha256'],profile_id=profile.profile_id,
        active_robots=list(actual),grid_s=float(grid_s),maximum_registered_delay_s=float(maximum_delay_s),candidates=candidates,
        ordering='lex(Cmax_s,total_initial_wait_s)',continuous_global_optimality_claimed=False,geometry_queries=0)


def candidate_feedback(clock,verification):
    """A trusted bound physical witness excludes only this exact clock tuple."""
    unsigned=dict(clock);signature=unsigned.pop('clock_sha256',None)
    require(signature==fingerprint(unsigned),'Candidate clock changed')
    require(verification.get('clock_sha256')==signature and verification.get('profile_id')==clock['profile_id']
        and verification.get('assignment_id')==clock['assignment_id'],'Feedback belongs to another exact clock')
    physical=False
    rows_by_time={row['time_s']:row['robots']for row in clock['rows']}
    if (verification.get('status')=='failed_pair'and verification.get('source_CAD')is True
        and verification.get('terminal_error')is None and verification.get('within_wall_budget',True)is True):
        for record in verification.get('failures',[]):
            request=record.get('request',{});answer=record.get('answer',{});raw=dict(request);rsha=raw.pop('request_sha256',None)
            require(rsha==fingerprint(raw)and request.get('clock_sha256')==signature
                and answer.get('request_sha256')==rsha,'Conflict witness request is not bound to this clock')
            a,b=request.get('robot_a'),request.get('robot_b');states=rows_by_time.get(request.get('time_s'))
            require(states is not None and a in ROBOTS and b in ROBOTS and a!=b
                and request.get('state_a')==states[a]and request.get('state_b')==states[b],
                'Conflict witness states/time do not belong to the exact candidate clock')
            lb=answer.get('lower_bound_m');upper=answer.get('upper_bound_m');ref=answer.get('refinement')or{}
            bound=(record.get('late')is False and answer.get('atomic_late')is False and answer.get('source_CAD')is True
                and finite(lb)and 0<=lb<.007 and ref.get('status')=='surface_observed'
                and ref.get('atomic_late')is False and ref.get('source_geometry_sha256')=='b6d04686077ac4cf9e8f6d0e6cbc86b51a613e8788f23a4b86414a8fdb7c9512'
                and ref.get('source_api')=='original StationGeometry._query(refine_self=True)'
                and ref.get('request_sha256')==answer.get('pair_request_sha256')
                and ref.get('lower_bound_m')==lb and ref.get('capped')is False
                and type(ref.get('query_count'))is int and ref['query_count']>0)
            contact=(answer.get('contact_confirmed')is True and lb==upper==0. and ref.get('surface_contact')is True
                and ref.get('minimum_distance_upper_bound_m')==0.
                and type(ref.get('contact_confirmation_calls'))is int and ref['contact_confirmation_calls']>=1)
            upper_failure=(answer.get('contact_confirmed')is False and finite(upper)and lb<=upper<.007
                and ref.get('minimum_distance_upper_bound_m')==upper and ref.get('guard_m')==2e-6
                and upper>=math.nextafter(lb+4e-6,math.inf))
            physical=physical or bool(bound and(contact or upper_failure))
    return dict(schema='initial_wait_candidate_feedback/v1',excluded=physical,
        excluded_clock_sha256=signature if physical else None,route_excluded=False,task_excluded=False,
        status='confirmed_current_clock_conflict'if physical else'unknown_no_exclusion',
        unresolved_or_low_lower_bound_is_not_physical_failure=True)
