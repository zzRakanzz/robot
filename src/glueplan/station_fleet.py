"""Station worker entry for the simulation-only fleet refinement stage."""
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import numpy as np
from .connection_review import review_connections, repair_connection_gaps
from .fleet_evidence import connection_scope, match_connections
from .fleet_chains import candidate_chains
from .fleet_launch import reserve_with_returns
from .fleet_repair import recover_missing, check_peers
from .search_clearance import search_clearance


def align_verified_fleet(fleet, duration, pose, distance, *, limit):
    """Align valve windows and advance the prefix on an already reviewed batch."""
    from .window_extension import align_intervals
    from .solo_timing import compress_before_overlap
    aligned=align_intervals(fleet,pose,distance,limit=min(16,limit))
    return compress_before_overlap(aligned,duration,pose,distance,align_prefix=True)


def optimize_verified_clock(fleet, arms, rail, joints, air, speed_ok, pose, distance,
                            *, step_s, max_trials, timing_risk, progress, finish_phase):
    """Run the same post-planning clock search on any reviewed station batch."""
    from .solo_timing import air_duration
    from .fleet_export import execution_summary
    from .air_profile import refine as refine_air_profile
    fleet=refine_air_profile(fleet,arms,rail,joints,air,speed_ok,pose,distance)
    finish_phase('air_profile')
    if max_trials and not fleet['pending']:
        from .air_profile import relaunch
        fleet=relaunch(fleet,pose,distance,step_s=step_s,forecast=timing_risk)
        finish_phase('relaunch')
        from .air_profile import reserve_compressed
        progress(dict(stage='fleet_compressed_reservation',message='逐臂压缩空程并重新核验共同时间表'))
        fleet=reserve_compressed(fleet,air_duration(arms,rail,joints,air,speed_ok,min_edge_s=.005),
                                 pose,distance,step_s=step_s,forecast=timing_risk)
        finish_phase('compressed_reservation')
        from .paired_repair import align_paired_waits
        fleet=align_paired_waits(fleet,pose,distance,limit=max_trials,
                                 forecast=timing_risk,progress=progress)
        finish_phase('paired_waits')
    return dict(fleet,**execution_summary(fleet['paths']))


def _save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,allow_nan=False,ensure_ascii=False),encoding='utf8')
    temp.replace(path)


def _digest(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _save_recovery(path,key,snapshot):
    state=dict(snapshot,recovery_key=key)
    if 'search_state' in state:
        state['search_state']=json.loads(json.dumps(state['search_state'],allow_nan=False,
                                                   default=lambda v:v.tolist()))
    _save(path,dict(state,checksum=_digest(state)))


def _trace_history(path,key):
    """Store completed projections and rejected candidate prefixes for this solve."""
    history={}
    if path.is_file():
        data=json.loads(path.read_bytes())
        if data.get('key')==key:
            if data.pop('checksum',None)!=_digest(data):
                raise ValueError('Damaged projection history')
            history=data['waves']
    def finish(wave,task,item):
        row=json.loads(json.dumps(item,allow_nan=False,default=lambda x:x.tolist()))
        history.setdefault(str(wave),{})[task]=row
        data=dict(key=key,waves=history)
        _save(path,dict(data,checksum=_digest(data)))
    return history,finish


def _resume_entries(file, key, solve, notify):
    """Reuse finished search groups only. A bridge still needs full trip review."""
    history,finish=_trace_history(file,key)
    def search(path,group,**options):
        robot=group[0]['robot']
        options['gates']=tuple(options['gates'])
        inputs=[path,group,options['budget'],options['gates']]
        token=sha256(json.dumps(inputs,sort_keys=True,allow_nan=False,
                                 default=lambda x:x.tolist()).encode()).hexdigest()
        if token in history.get(robot,{}):
            result=history[robot][token]
            notify(dict(stage='entry_group_restored',robot=robot,task=group[0]['task'],
                        calls=result['calls'] if result else 0,
                        joined=bool(result and result['joined'])))
            return result
        result=solve(path,group,**options)
        finish(robot,token,result)
        return result
    return search


def _resume_recovery(path,key,launch,curves,pose,distance):
    """Only an accepted schedule from this exact solve may replace its launch."""
    if not key or not path.is_file():
        return launch
    state=json.loads(path.read_bytes())
    if state.get('recovery_key')!=key:
        return launch
    if state.pop('checksum',None)!=_digest(state):
        raise ValueError('Damaged fleet recovery checkpoint')
    paths=state['paths']
    def jobs(group):
        return [e['task'] for p in group.values() for e in p['events'] if e['phase']=='glue']
    tasks=jobs(paths)
    if (set(paths)!=set(launch['paths']) or len(set(tasks))!=len(tasks)
            or not set(jobs(launch['paths']))<set(tasks)<=set(curves)
            or sorted(set(curves)-set(tasks))!=state['pending']):
        raise ValueError('Mismatched recovered fleet')
    report=check_peers(paths,pose,distance)
    if not report['passed']:
        raise ValueError('Recovered fleet has a peer conflict')
    return dict(paths=paths,report=report,pending=state['pending'],
                attempts=state.get('attempts',[]),
                search_state=state.get('search_state'),mode_digest=state.get('mode_digest'))


def static_history(clearance):
    """Exact static distances within one immutable station refinement only."""
    @lru_cache(maxsize=32768)
    def measure(robot,tool,raw):
        return clearance(robot,tool,np.frombuffer(raw,dtype=np.float64))
    def lookup(robot,tool,q):
        v=np.asarray(q,dtype=np.float64)
        if v.shape!=(7,) or not np.isfinite(v).all():
            raise ValueError('Expected seven finite axes')
        return measure(robot,tool,v.tobytes())
    lookup.cache_info=measure.cache_info
    lookup.upper_bound_m=getattr(clearance,'upper_bound_m',np.inf)
    return lookup


def pair_history(geometry,physical):
    """Reuse identical joint pairs only within one fixed installation and tool assembly."""
    def key(robot,q):
        v=np.asarray(q,dtype=np.float64)
        if v.shape!=(7,) or not np.isfinite(v).all():
            raise ValueError('Expected one finite rail and six joints')
        return robot,v.tobytes()

    @lru_cache(maxsize=512)
    def placed(state):
        robot,raw=state
        return geometry.pose(physical[robot],np.frombuffer(raw,dtype=np.float64))

    @lru_cache(maxsize=196608)
    def distance(a,b):
        return geometry.pair_clearance(placed(a),placed(b)).distance_m

    return key,distance


def simplify_air_ports(transfers,arms,certified):
    """Choose outlets on a common rigid assembly before binding connection evidence."""
    from ._engine.workspace.abb_planner_release.backend.sdk_air_retiming import minimize_air_port_changes
    out=[];changes=[]
    for p in transfers:
        r=p['robot_id']
        groups={t:tuple(np.asarray(arm.mount).ravel()) for (robot,t),arm in arms.items() if robot==r}
        def qualifies(i,t):
            a,b=p['q7'][i:i+2]
            return certified(r,t,a,b,p['time_s'][i+1]-p['time_s'][i])
        update=minimize_air_port_changes(p,groups,qualifies)
        if update:
            changes.append(dict(robot=r,proposal=p['proposal_id'],before=len(p['nozzle_selection_events']),
                                after=len(update['nozzle_selection_events'])))
            p=dict(p,**update,current_connection_verified=False)
        out.append(p)
    return out,changes


def finish_schedule(fleet, curves, arms, clearance, duration, dry_duration, pose, distance, *,
                    policy, rail, joints, air, speed_ok, timing_risk, max_trials, progress):
    """Balance an already complete fleet, then advance free holds and returns."""
    from .receiver_balance import share_work
    from .wait_repair import release_after_overlap
    from .air_profile import coordinate_return, shorten_transfers, trim_rail_excursions
    if max_trials<=0 or fleet['pending'] or not fleet['report']['passed']:
        return fleet
    if policy.get('mode')=='opposite_side_required':
        fleet=share_work(fleet,curves,arms,clearance,duration,dry_duration,pose,distance,
                         centre_y=policy['center_y_m'],speeds=np.r_[rail,joints],
                         limit=min(max_trials,len(fleet['paths'])),progress=progress,forecast=timing_risk)
    fleet=release_after_overlap(fleet,pose,distance,forecast=timing_risk,
                                limit=min(max_trials,27),progress=progress)
    fleet=coordinate_return(fleet,arms,rail,joints,air,speed_ok,clearance,pose,distance,
                             limit=min(max_trials,21),progress=progress)
    from .window_extension import redistribute_launch
    fleet=redistribute_launch(fleet,pose,distance,timing_risk,limit=max_trials,progress=progress)
    from .reservation_blocks import align_reservations, widen_clearance, advance_shared_wait
    fleet=trim_rail_excursions(fleet,air,speed_ok,clearance,pose,distance,
                                limit=min(2*max_trials,48),progress=progress)
    fleet=align_reservations(fleet,pose,distance,limit=min(max_trials,48),
                             forecast=timing_risk,progress=progress)
    from .advance_graph import advance_fleet
    from .solo_timing import air_duration
    dry_time=air_duration(arms,rail,joints,air,speed_ok,min_edge_s=.005)
    fleet=advance_fleet(fleet,dry_time,pose,distance,forecast=timing_risk,
                        limit=min(max_trials,40),progress=progress)
    if policy.get('mode')=='opposite_side_required':
        from .receiver_balance import fill_idle
        fleet=fill_idle(fleet,curves,arms,clearance,duration,dry_duration,pose,distance,
                        centre_y=policy['center_y_m'],speeds=np.r_[rail,joints],
                        limit=min(max_trials,12),progress=progress,forecast=timing_risk)
    fleet=shorten_transfers(fleet,arms,rail,joints,air,speed_ok,clearance,pose,distance,
                            limit=min(2*max_trials,64),progress=progress)
    fleet=advance_shared_wait(fleet,pose,distance,limit=max_trials,progress=progress)
    return widen_clearance(fleet,pose,distance,limit=min(max_trials,16),
                            forecast=timing_risk,progress=progress)


def eligible_owners(curves, bases, policy):
    """A reflection plane may guide IK but cannot change ownership."""
    from ._engine.workspace.abb_planner_release.backend.cross_side_constraint import evaluate_owner
    return {task: frozenset(robot for robot,xyz in bases.items()
                            if evaluate_owner(points,robot,xyz,policy)['allowed'])
            for task,points in curves.items()}


def _fleet_geometry(station,progress):
    from current_initial_geometry import verify_initial_state
    from paper_cooperative_runtime import StationGeometrySource
    geo=StationGeometrySource(station,progress)
    verify_initial_state(station,geo,progress)
    if not station.park_valid:
        raise ValueError('Initial geometry rejected')
    arms={(r,t):geo.arm(r,t) for r in station.robots for t in sorted(station.tools)}
    physical={r:arms[r,sorted(station.tools)[0]] for r in station.robots}
    if any(not np.array_equal(physical[r].mount,a.mount) for (r,t),a in arms.items()):
        raise ValueError('Multiple tool assemblies require distinct geometry')
    return geo,arms,physical


def _release_park_waits(fleet, geo, physical, pose, distance, request, progress):
    from .progress_retiming import redistribute_waits
    body = geo.geometry
    return redistribute_waits(fleet, pose, distance, rounds=request['max_trials'],
        progress=progress, probe=(lambda r, q: body.pose(physical[r], q),
                                  lambda a, b: body.pair_clearance(a,b).distance_m))


def retime(station,request,progress):
    """Adjust paired waits on a native batch without rerunning spatial planning."""
    from .fleet_export import read_reviewed, tables, execution_summary
    from .paired_repair import align_paired_waits
    from .shift_forecast import station_ranker, forecast_shift
    from .api import solver_fingerprint
    from . import __version__
    fleet,source=read_reviewed(station,Path(request['source_directory']))
    geo,_,physical=_fleet_geometry(station,progress)
    pose,distance=pair_history(geo.geometry,physical)
    ranker=station_ranker(station.scenario.profile,geo.arm) if request['neural_ranking'] else None

    def forecast(paths,pair,t):
        score=forecast_shift(paths,pair,t,ranker)
        return None if score is None else score['collision_risk_score']

    # Preserve the spatial search evidence. Do not carry the old clock's
    # optimization diagnostics forward as if they belonged to the new clock.
    batch={k:fleet[k] for k in ('paths','report','pending','binding','launch_owners','attempts',
           'terminal_tools','peer_retry','receiver_transfers','ownership_summary') if k in fleet}
    result=align_paired_waits(batch,pose,distance,limit=request['max_trials'],
            forecast=forecast if ranker else None,progress=progress)
    result=_release_park_waits(result,geo,physical,pose,distance,request,progress)
    result.update(execution_summary(result['paths']))
    details=dict(parent_fleet_sha256=source['fleet_sha256'],sdk_version=__version__,
                 solver_sha256=solver_fingerprint(),max_trials=request['max_trials'],
                 changed=result['paths']!=fleet['paths'],
                 progress_retiming=result.get('progress_retiming'),
                 ranking_enabled=bool(ranker and not ranker.disabled_reason),
                 model_sha256=ranker.model.model_sha256 if ranker else None,
                 forward_calls=ranker.model.forward_calls if ranker else 0)
    result['retiming']=details
    digest=sha256(json.dumps(result,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    binding=dict(source,fleet_sha256=digest,retiming=details)
    return tables(station,result,binding)


def refine(station,request,progress):
    from ._engine.workspace.abb_planner_release.backend.cross_side_constraint import resolve_policy, validate_assignments
    from retained_air_timing import qualify_retained_air_segment
    from curve_mode_planner import _air_edge_durations
    run=request['paper_run_id']
    if not re.fullmatch('[0-9a-f]{32}',run):
        raise ValueError('Invalid run identifier')
    folder=station.results_dir/'paper_closed_loop'/run
    def read(name):
        return json.loads((folder/(name+'.json')).read_bytes())
    result=read('result')
    expected=dict(run_id=run,assignment_id=request['assignment_id'],
                  scenario_id=station.scenario.scenario_id,
                  planning_profile_id=request['planning_profile_id'],
                  execution_domain='virtual_tcp_route_simulation',
                  physical_components=station.paper_physical_components)
    mismatch=[k for k in expected if result[k]!=expected[k]]
    if request['execution_domain']!=expected['execution_domain']:
        mismatch.append('request domain')
    if mismatch:
        raise ValueError('Different station inputs: '+', '.join(mismatch))
    ids=result['requested_task_ids']
    if not ids or not set(ids)<=set(station.seams):
        raise ValueError('Unknown task scope')
    transfers=read('transfer_paths')
    initial={r:station.parks[r]['q'] for r in station.robots}
    from paper_cold_modes import user_provider
    unresolved=set(ids)-set(result['covered_task_ids'])
    hints=[]
    partials={}
    if unresolved and request['max_trials']:
        provider=user_provider(station)
        hints=[m for m in provider.get('modes',[]) if m['task_id'] in unresolved
               and m['body_self_verified'] and m['current_numeric_pass']]
        for task in unresolved-{m['task_id'] for m in hints}:
            if task in provider.get('partial_knots',{}):
                partials[task]=provider['partial_knots'][task]
        del provider
    idle_horizon=None
    if not result['covered_task_ids']:
        if not hints or not request.get('entry_budget'):
            return dict(status='no_connected_chain',requested_count=len(ids),verified_count=0,
                        joint_verified=False,pending=ids)
        # Even the shortest process needs this much time. The first
        # insertion replaces a parked placeholder, never appends to it.
        idle_horizon=min(m['process']['time_s'][-1] for m in hints)
    chains=candidate_chains(read('master'),read('selected_modes'),transfers,initial,
                            idle_horizon=idle_horizon)
    allocated=[e['task'] for p in chains['paths'].values() for e in p['events'] if e['phase']=='glue']
    if set(allocated)!=set(result['covered_task_ids']) or not set(allocated)<=set(ids):
        raise ValueError('Candidate chains differ from current assignment')
    geo,arms,physical=_fleet_geometry(station,progress)
    cfg=station.config
    rail=cfg['planning_rail_speed_limit_m_s']
    joints=np.deg2rad(cfg['planning_joint_speed_limits_deg_s'])
    air=cfg['air_tcp_speed_limit_m_s']
    glue=cfg['dispense_tcp_speed_limit_m_s']
    def speed_ok(r,t,x,y,dt,limit=air):
        return qualify_retained_air_segment(arms[r,t],x,y,dt,robot_id=r,tool_symbol=t,
            rail_speed_m_s=rail,joint_speed_limits_rad_s=joints,air_tcp_speed_limit_m_s=limit,
            budget_available=lambda:True)['certified']
    transfers,changes=simplify_air_ports(transfers,arms,speed_ok)
    if changes:
        chains=candidate_chains(read('master'),read('selected_modes'),transfers,initial)
    from .motion_bounds import MotionBounds
    from exact_subset_body_adapter import ExpandedSubsetBodySurfaces
    geo.ensure_body()
    wide=ExpandedSubsetBodySurfaces(geo.geometry_module,geo.full_geometry,.014,geo.body.cache)
    bounds=MotionBounds(geo.body,wide,geo.geometry_module.NUMERICAL_GUARD_M)
    clearance=static_history(search_clearance(geo,body=bounds))
    limits=dict(margin_m=.001,shifts_m=[-.001,0.,.001],rail=rail,joints=joints.tolist(),
                air=air,glue=glue,step=[.025,.004,.01],profile=result['planning_profile_id'],
                review_sha256=sha256(Path(__file__).with_name('connection_review.py').read_bytes()).hexdigest())
    identity=[result['scenario_id'],result['physical_components']]
    if allocated:
        scope=connection_scope(identity,transfers,limits)
    else:
        scope=sha256(json.dumps([identity,limits,initial,hints],sort_keys=True,
                                allow_nan=False).encode()).hexdigest()
    out=folder/'fleet_refinement'/scope
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/'connections.json'
    evidence=json.loads(receipt.read_bytes()) if receipt.exists() else dict(scope=scope,records=[])
    if evidence['scope']!=scope:
        raise ValueError('Stale connection data')
    summary=dict(run_id=run,assignment_id=result['assignment_id'],scope=scope,air_port_changes=changes,
                 requested_count=len(ids),candidate_count=len(allocated),joint_verified=False,
                 controller_certified=False,process_qualified=False,output_dir=str(out))
    done={row['proposal']for row in evidence['records']}
    remaining=sorted((p for p in transfers if p['proposal_id'] not in done),
                     key=lambda x:x['time_s'][-1])
    def record(row):
        evidence['records'].append(row)
        _save(receipt,evidence)
        progress(dict(stage='fleet_connections',completed=len(evidence['records']),
                      total=len(transfers),message=row['proposal'],robot_id=row['robot'],
                      static_pass=row['static_pass'],failure=row['failure'],samples=row['samples']))
    review_connections(remaining[:request['connection_limit']],arms,speed_ok,clearance,
                       on_result=record,on_samples=progress)
    if (allocated and request['max_trials']>0 and len(evidence['records'])==len(transfers)
            and any(not row['static_pass'] for row in evidence['records'])):
        repaired,records,bends=repair_connection_gaps(
            transfers,evidence['records'],arms,speed_ok,clearance,
            limit=min(request['max_trials'],8),margin=limits['margin_m'])
        if bends:
            original_scope=scope
            transfers=repaired
            chains=candidate_chains(read('master'),read('selected_modes'),transfers,initial)
            scope=connection_scope(identity,transfers,limits)
            out=folder/'fleet_refinement'/scope
            out.mkdir(parents=True,exist_ok=True)
            evidence=dict(scope=scope,records=records)
            _save(out/'connections.json',evidence)
            _save(out/'connection_repairs.json',dict(source_scope=original_scope,
                  scope=scope,changes=bends,paths=[p for p in transfers if
                  any(b['proposal']==p['proposal_id'] for b in bends)]))
            summary.update(scope=scope,output_dir=str(out),connection_repairs=bends)
            progress(dict(stage='fleet_connection_repair',completed=len(bends),
                          message='调整关胶段内部受阻点，各方向独立复核'))
    # Require independent evidence even when input paths have an older pass flag.
    chains['pending_connections']=[p['proposal_id']for p in transfers]
    if allocated:
        chains=match_connections(chains,transfers,identity,limits,evidence)
    summary.update(checked=len(evidence['records']),total_connections=len(transfers),
                   pending_connections=chains['pending_connections'])
    if chains['pending_connections']:
        summary['status']='connections_pending' if summary['checked']<len(transfers) else 'connection_repair_required'
        return summary
    pose,distance=pair_history(geo.geometry,physical)
    from .shift_forecast import reservation_forecast,forecast_shift,station_ranker
    ranker=station_ranker(station.scenario.profile,geo.arm)
    model=ranker.model
    summary['temporal_reference']=dict(basis='registered_station_initial_pair',
        e1_reversed=sorted(ranker.reversed_e1),disabled_reason=ranker.disabled_reason)
    def timing_risk(test,pair,t):
        value=forecast_shift(test,pair,t,ranker)
        return None if value is None else value['collision_risk_score']
    def dry_duration(r,t,x,y):
        dt=float(_air_edge_durations([x,y],arms[r,t],joints,rail,air)[0])
        return dt if dt>0 and speed_ok(r,t,x,y,dt) else None
    from .solo_timing import air_duration
    launch=reserve_with_returns(chains,pose,distance,dry_duration,clearance,
                                edge_duration=air_duration(arms,rail,joints,air,speed_ok,min_edge_s=.005),
                                step_s=request['launch_step_s'],max_trials=30000,progress=progress,forecast=timing_risk)
    summary['launch_model_forwards']=model.forward_calls
    forwards={}
    def finish_phase(phase):
        forwards[phase]=model.forward_calls-sum(forwards.values())
        progress(dict(stage='fleet_temporal_inference',phase=phase,phase_forwards=forwards[phase],
                      total_forwards=model.forward_calls))
    finish_phase('launch')
    summary['return_comparison']=launch.get('return_comparison')
    _save(out/'launch.json',launch)
    if not launch['joint_verified']:
        return dict(summary,status='fleet_timing_pending')
    def duration(r,t,x,y,gun):
        limit=glue if gun else air
        dt=float(_air_edge_durations([x,y],arms[r,t],joints,rail,limit)[0])
        if not speed_ok(r,t,x,y,dt,limit):
            raise ValueError('Unqualified timing')
        return dt
    curves={k:[n['xyz_m'] for n in station.seams[k]['nodes']] for k in ids}
    policy=resolve_policy(result.get('constraint',{}).get('policy')).to_dict()
    bases={r:a.base_zero[:3,3].tolist() for r,a in physical.items()}
    allowed=eligible_owners(curves,bases,policy)
    checkpoint=out/'checkpoint.json'
    job=request.get('recovery_job')
    key=_digest([job,run,scope,request['assignment_id'],curves,launch['paths'],policy,bases]) if job else None
    start=_resume_recovery(checkpoint,key,launch,curves,pose,distance)
    from .base_windows import base_windows
    initial_pairs=base_windows(launch['paths'],physical,geo.geometry)
    mode_digest=_digest([hints,partials,'air_anchor_v11',rail,joints.tolist(),request['max_trials']])
    search_state=start.get('search_state') if start.get('mode_digest')==mode_digest else None
    if start is not launch:
        progress(dict(stage='fleet_restored',pending_task_ids=start['pending'],
                      entry_budget_remaining=search_state['entry_left'] if search_state else None,
                      completed=len(ids)-len(start['pending']),total=len(ids),
                      message='已恢复同一批次的修复路线并复核机间净距'))
    def event(row):
        progress(dict(stage='fleet_recovery',message=row['task'],attempt=row))
    def accepted(snapshot):
        snapshot['mode_digest']=mode_digest
        snapshot['attempts']=start.get('attempts',[])+snapshot['attempts']
        _save_recovery(checkpoint,key,snapshot)
        row=snapshot['accepted']
        progress(dict(stage='fleet_recovered',task_id=row['task'],
                      recovered_task_ids=row.get('group_tasks',[row['task']]),
                      robot_id=row['robot'],pending_task_ids=snapshot['pending'],
                      completed=len(ids)-len(snapshot['pending']),total=len(ids),
                      message='已核验并插入当前时间表，仍需整批复核'))
    from .opening_modes import opening_modes
    plane=request.get('reflection_plane_y_m')
    trace_history=on_trace_finish=None
    if key and (not search_state or search_state.get('projection_cursor')) and plane is not None and request['max_trials']:
        trace_key=_digest([key,mode_digest,request['max_trials'],plane])
        trace_history,on_trace_finish=_trace_history(out/'trace_history.json',trace_key)
        if trace_history:
            finished=sum(not row or 'rejected_prefix' not in row
                         for wave in trace_history.values() for row in wave.values())
            progress(dict(stage='fleet_trace_restored',completed=finished,
                          message='恢复本批次沿胶搜索进度，接入和机间净距仍需复核'))
    def search_openings(current,pending):
        history,finish={},None
        if key:
            opening_key=_digest([key,mode_digest,plane,list(current),current,sorted(pending),
                                 [sha256(Path(__file__).with_name(name+'.py').read_bytes()).hexdigest()
                                  for name in ('opening_modes','wrist_directions','route_recovery')]])
            history,finish=_trace_history(out/'opening_history.json',opening_key)
        return opening_modes(current,pending,arms,geo,clearance,duration,plane,progress=event,
                             axis_speeds=np.r_[rail,joints],completed=history.get('opening'),
                             on_complete=finish,partials=partials,allowed_owners=allowed)
    entry_solver=None
    if key and request.get('entry_budget',0):
        from .joint_entry import joint_entry
        entry_key=_digest([key,mode_digest,plane,request['entry_budget'],
                          [sha256(Path(__file__).with_name(name+'.py').read_bytes()).hexdigest()
                           for name in ('joint_entry','opposite_entry','frontiers','opening_sweep')]])
        entry_solver=_resume_entries(out/'entry_groups.json',entry_key,joint_entry,event)
    if start is launch and plane is not None and request['max_trials']:
        from .transfer_corridor import restore_entries
        completed={e['task'] for path in launch['paths'].values()
                   for e in path['events'] if e['phase']=='glue'}
        missing=sorted(set(curves)-completed)
        if completed and missing:
            base=dict(paths=launch['paths'],pending=missing,report=launch['report'])
            lift=restore_entries(base,curves,arms,clearance,duration,pose,distance,
                                 plane=plane,allowed=allowed,limit=min(6,request['max_trials']),
                                 forecast=reservation_forecast(ranker),
                                 air_duration=air_duration(arms,rail,joints,air,speed_ok),progress=event)
            if len(lift['pending'])<len(missing):
                rows=[]
                for v in lift['peer_retry']['accepted']:
                    for k in v['tasks']:
                        tool=next(e['tool'] for e in lift['paths'][v['robot']]['events']
                                  if e['phase']=='glue' and e['task']==k)
                        rows.append(dict(stage='accepted',method='transferred_corridor',
                                         task=k,robot=v['robot'],tool=tool,group_tasks=v['tasks'],
                                         anchor=v['anchor'],advance_s=v['advance_s'],
                                         shared_dry_s=v.get('shared_dry_s',0.)))
                snapshot=dict(paths=lift['paths'],pending=lift['pending'],report=lift['report'],
                              attempts=rows,accepted=rows[-1])
                accepted(snapshot)
                start=snapshot
    from .wrist_reservation import recover_strokes
    def stroke_repair(paths, pending, sources):
        return recover_strokes(paths, pending, sources, arms, allowed, np.r_[rail,joints],
            clearance, duration, air_speed=air, speed_ok=speed_ok, limit=request['max_trials'],
            pose=lambda r,q:geo.geometry.pose(physical[r],q),
            distance=lambda a,b:geo.geometry.pair_clearance(a,b).distance_m, notify=event)
    deferred={}
    fleet=recover_missing(start['paths'],curves,arms,clearance,duration,pose,distance,
        entry_solver=entry_solver,deferred=deferred,allowed_owners=allowed,stroke_repair=stroke_repair,
        qualified_air_duration=air_duration(arms,rail,joints,air,speed_ok),
        opening_search=search_openings if plane is not None and request.get('entry_budget',0) else None,
        process_modes=hints,entry_budget=request.get('entry_budget',0),geometry=geo,
        axis_speeds=np.r_[rail,joints],
        reflection_plane_y_m=request.get('reflection_plane_y_m'),
        allowed_waits=lambda r,p:[i for i,e in enumerate(p['events']) if e['phase']=='wait'],
        max_trials=request['max_trials'],forecast=reservation_forecast(ranker),
        on_attempt=event,on_accept=accepted,search_state=search_state,
        trace_history=trace_history,on_trace_finish=on_trace_finish,projection_paths=launch['paths'])
    finish_phase('recovery')
    fleet['attempts']=start.get('attempts',[])+fleet['attempts']
    summary['wrist_recovered_tasks']=[v['task'] for v in fleet['attempts']
        if v.get('stage')=='accepted' and v.get('method')=='wrist_reservation']
    fleet['launch_owners']={e['task']:r for r,p in launch['paths'].items()
                            for e in p['events'] if e['phase']=='glue'}
    summary['human_turn_forwards']=fleet.get('human_turn_forwards',0)
    if not allocated and len(fleet['pending'])==len(ids):
        return dict(summary,status='no_connected_chain',verified_count=0,pending=ids)
    if fleet['report'] is None:
        fleet['report']=start['report']
    from .solo_timing import compress_fleet
    progress(dict(stage='fleet_retiming',message='复核空行程速度与共同时间表'))
    fleet=compress_fleet(fleet,arms,rail,joints,air,speed_ok,pose,distance)
    summary['air_time_saved_s']=fleet.get('compression',{}).get('saved_s',0.)
    from .wait_repair import optimize_reservations
    progress(dict(stage='fleet_reservations',message='联合调整等待与末机空程，复核共同时间表'))
    fleet=optimize_reservations(fleet,arms,rail,joints,air,speed_ok,pose,distance,timing_risk)
    summary['reservation_time_saved_s']=fleet['reservation_repair']['saved_s']
    finish_phase('reservations')
    from .park_links import reassign_park_time,retain_process_clock
    fleet=reassign_park_time(fleet,dry_duration,clearance,pose,distance,forecast=timing_risk,
                             progress=lambda item:progress(dict(stage='fleet_park',
                                 message='复核中途回位与共同时间调整',candidate=item)))
    summary['park_repair']=fleet.get('park_repair')
    fleet=retain_process_clock(fleet,dry_duration,clearance,pose,distance)
    summary['fixed_clock_park']=fleet.get('fixed_clock_park')
    from .park_links import compact_detours
    fleet=compact_detours(fleet,air_duration(arms,rail,joints,air,speed_ok),clearance,
                          pose,distance,progress=progress)
    summary['detour_repair']=fleet.get('detour_repair')
    finish_phase('park')
    if not fleet['pending'] and plane is not None and request['max_trials']:
        from .fleet_repair import rebalance_strokes
        fleet=rebalance_strokes(fleet,curves,arms,clearance,duration,pose,distance,
            dry_duration=dry_duration,allowed_owners=allowed,
            centre_y=plane,limit=min(len(arms),request['max_trials']),progress=progress,
            forecast=reservation_forecast(ranker))
        summary['stroke_transfer']=fleet.get('stroke_transfer')
        finish_phase('transfer')
    from .launch_alignment import align_launches,align_wait_windows
    progress(dict(stage='fleet_alignment',message='在末机完工时间内调整等待和开胶区间，复核全部机械臂'))
    fleet=align_wait_windows(fleet,pose,distance,timing_risk)
    summary['wait_alignment']=fleet.get('wait_alignment')
    fleet=align_launches(fleet,pose,distance,timing_risk)
    summary['launch_alignment']=fleet.get('launch_alignment')
    finish_phase('alignment')
    if all(any(e['phase']=='glue' for e in p['events']) for p in fleet['paths'].values()):
        from .rail_coordination import coordinate_rails
        progress(dict(stage='fleet_rails',message='检查相邻胶路的并行区间和导轨净距'))
        fleet=coordinate_rails(fleet,arms,curves,np.r_[rail,joints],air,glue,speed_ok,
                               clearance,pose,distance,forecast=timing_risk,
                               progress=lambda info:progress(dict(stage='fleet_rails',
                                   message='复核替代轨位和相邻空程',candidate=info)))
        summary['rail_coordination']=fleet.get('rail_coordination')
        finish_phase('rails')
        from .progress_corridor import conflicting_pair,coordinate_pair
        pair=conflicting_pair(fleet['paths'],(summary['launch_alignment'] or {}).get('trials',[]))
        if pair:
            progress(dict(stage='fleet_corridor',message='按两机运动进度查找可进入和退出的共同加工区间',pair=list(pair)))
            update=coordinate_pair(fleet['paths'],pair,pose,distance,forecast=timing_risk)
            if update:
                fleet.update(update)
                summary['coordination']=update['coordination']
        finish_phase('corridor')
        from .launch_alignment import extend_overlap,advance_groups,release_tail
        progress(dict(stage='fleet_advance',message='保留臂间相对时序，压缩末机启动和转场等待'))
        fleet=advance_groups(fleet,pose,distance,timing_risk)
        fleet=release_tail(fleet,pose,distance)
        summary['group_advance']=fleet.get('group_advance')
        summary['tail_release']=fleet.get('tail_release')
        finish_phase('fleet_advance')
        progress(dict(stage='local_alignment',message='保留已完成的运动，调整关胶等待以延长共同开胶区间'))
        fleet=extend_overlap(fleet,pose,distance,timing_risk)
        summary['local_alignment']=fleet.get('local_alignment')
        finish_phase('local_alignment')
        from .window_schedule import select_windows,schedule_windows
        def predict(block,pair):
            span=max(p['time_s'][-1] for p in block.values())
            predictions=[forecast_shift(block,pair,span*f,ranker)
                         for f in (.25,.5,.75)]
            return max((v['collision_risk_score'] for v in predictions if v),default=None)
        progress(dict(stage='fleet_windows',message='筛选多机同时加工区间并复核相对运动'))
        windows=select_windows(fleet['paths'],pose,distance,limit=24,predict=predict)
        fleet=schedule_windows(fleet,windows,pose,distance,forecast=timing_risk)
        if not windows['compatible_groups'] and request['max_trials']:
            from .base_windows import relocate_blocked_pair
            fleet,probes=relocate_blocked_pair(fleet,base_windows(fleet['paths'],physical,geo.geometry),
                arms,curves,dry_duration,speed_ok,clearance,pose,distance,air,glue,
                limit=request['max_trials'],forecast=timing_risk,predict=predict,
                progress=lambda row:progress(dict(stage='fleet_rails',candidate=row,
                    message='根据基座间距调整轨位并复核共同开胶区间')))
            windows['base_adjustments']=probes
            summary['base_adjustment_trials']=len(probes)
            summary['base_local_windows']=sum(len(v.get('local_windows',())) for v in probes)
        summary['window_schedule']=fleet.get('window_schedule')
        _save(out/'window_candidates.json',windows)
        summary['local_window_count']=len(windows['accepted'])
        finish_phase('windows')
    from .park_links import shorten_return
    fleet=shorten_return(fleet,air_duration(arms,rail,joints,air,speed_ok),clearance,
                         pose,distance,limit=request['max_trials'])
    summary['return_trim']=fleet.get('return_trim')
    from .launch_alignment import align_park_departure,exchange_park_wait
    fleet=exchange_park_wait(fleet,pose,distance,limit=min(64,request['max_trials']))
    summary['park_exchange']=fleet.get('park_exchange')
    if deferred and fleet['pending']:
        from .fleet_repair import retry_peer_conflicts
        progress(dict(stage='fleet_recovery',message='按调整后的共同时间表复核进退场连接'))
        fleet=retry_peer_conflicts(fleet,deferred.values(),pose,distance,
            qualified_air_duration=air_duration(arms,rail,joints,air,speed_ok),
            forecast=reservation_forecast(ranker),limit=request['max_trials'],arms=arms)
        summary['peer_retry']=fleet.get('peer_retry')
        finish_phase('peer_retry')
    fleet=align_park_departure(fleet,pose,distance,limit=min(24,request['max_trials']))
    summary['park_departure']=fleet.get('park_departure')
    from .solo_timing import compress_return
    fleet=compress_return(fleet,air_duration(arms,rail,joints,air,speed_ok),pose,distance)
    summary['return_timing']=fleet.get('return_timing')
    from .launch_alignment import advance_last_wait
    fleet=advance_last_wait(fleet,pose,distance,limit=min(32,request['max_trials']))
    summary['last_wait_repair']=fleet.get('last_wait_repair')
    from .launch_alignment import rotate_park_prefix
    fleet=rotate_park_prefix(fleet,pose,distance,limit=min(8,request['max_trials']))
    summary['park_rotation']=fleet.get('park_rotation')
    from .launch_alignment import promote_return_group,realign_promoted
    fleet=promote_return_group(fleet,pose,distance,limit=min(16,request['max_trials']),progress=progress)
    summary['return_promotions']=fleet.get('return_promotions',[])
    from .solo_timing import compress_before_overlap
    if fleet.get('return_promotions'):
        finish_phase('return_promotions')
        fleet=realign_promoted(fleet,pose,distance,timing_risk,limit=min(16,request['max_trials']))
        summary['promotion_alignment']=fleet.get('promotion_alignment',[])
        finish_phase('promotion_alignment')
        fleet=compress_before_overlap(fleet,air_duration(arms,rail,joints,air,speed_ok),pose,distance)
    summary['common_advance']=fleet.get('common_advance')
    from .park_links import compact_port_returns
    fleet=compact_port_returns(fleet,arms,air_duration(arms,rail,joints,air,speed_ok),
                               clearance,pose,distance,limit=request['max_trials'],progress=progress)
    summary['port_return']=fleet.get('port_return')
    from .solo_timing import compress_tail
    fleet=compress_tail(fleet,air_duration(arms,rail,joints,air,speed_ok),pose,distance)
    summary['tail_timing']=fleet.get('tail_timing')
    from .window_extension import extend_overlap as align_adjacent_strokes
    fleet=align_adjacent_strokes(fleet,air_duration(arms,rail,joints,air,speed_ok,min_edge_s=.005),pose,distance)
    summary['window_extension']=fleet.get('window_extension')
    from .solo_timing import compress_free_motion
    fleet=compress_free_motion(fleet,air_duration(arms,rail,joints,air,speed_ok,min_edge_s=.005),
                               pose,distance)
    summary['free_motion']=fleet.get('free_motion')
    fleet=align_verified_fleet(fleet,air_duration(arms,rail,joints,air,speed_ok,min_edge_s=.005),
                               pose,distance,limit=request['max_trials'])
    summary['interval_updates']=fleet.get('interval_updates',[])
    summary['prefix_advance']=fleet.get('prefix_advance')
    fleet=optimize_verified_clock(fleet,arms,rail,joints,air,speed_ok,pose,distance,
                                  step_s=request['launch_step_s'],max_trials=request['max_trials'],
                                  timing_risk=timing_risk,progress=progress,finish_phase=finish_phase)
    fleet=finish_schedule(fleet,curves,arms,clearance,duration,dry_duration,pose,distance,
                          policy=policy,rail=rail,joints=joints,air=air,speed_ok=speed_ok,
                          timing_risk=timing_risk,max_trials=request['max_trials'],progress=progress)
    from .loop_exchange import reorder_and_reserve
    finish_phase('release_after_overlap')
    search=dict(screen_pose=lambda r,q:geo.geometry.pose(physical[r],q),
                screen_bounds=lambda p:p.bounds,
                screen_distance=lambda x,y:geo.geometry.pair_clearance(x,y).distance_m,
                limit=request['max_trials'],forecast=timing_risk,progress=progress)
    fleet=reorder_and_reserve(fleet,pose,distance,
                speed_ok=lambda r,t,x,y,dt:speed_ok(r,t,x,y,dt,air),**search)
    finish_phase('visit_order')
    if policy.get('mode')=='opposite_side_required':
        from .receiver_balance import share_critical_work
        fleet=share_critical_work(fleet,curves,arms,clearance,duration,dry_duration,pose,distance,
                                   centre_y=policy['center_y_m'],speeds=np.r_[rail,joints],**search)
    summary['visit_order']=fleet.get('visit_order')
    for key in ('receiver_transfers','released_holds','coordinated_returns','dry_transfers','rail_trims','reservation_moves'):
        summary[key]=fleet.get(key,[])
    summary['shared_release']=fleet.get('shared_release')
    summary['clearance_move']=fleet.get('clearance_move')
    summary['advance_graph']=fleet.get('advance_graph')
    summary['release_window']=fleet.get('release_window')
    finish_phase('critical_handoff')
    fleet=_release_park_waits(fleet,geo,physical,pose,distance,request,progress)
    summary['progress_retiming']=fleet.get('progress_retiming')
    for stage in ('air_profile','relaunch','compressed_reservation','paired_waits'):
        summary[stage]=fleet.get(stage)
    summary['fleet_temporal_inference']=fleet['fleet_temporal_inference']=dict(
        model_sha256=model.model_sha256,history_mode='last_state' if model.last_only else 'temporal',
        forecast_horizon_s=model.forecast_horizon_s,forward_calls=model.forward_calls,by_phase=forwards)
    fleet['air_port_changes']=changes
    fleet['terminal_tools']={path['robot_id']:path['tool_symbols'][-1] for path in transfers
                             if path['target_mode_id']=='initial:'+path['robot_id']}
    fleet['binding']=dict(run_id=run,assignment_id=result['assignment_id'],scope=scope)
    info=distance.cache_info()
    static=clearance.cache_info()
    summary['static_queries']=fleet['static_queries']=dict(evaluated=static.misses,
        separated_part_bounds=bounds.skipped,wide_query_cap_m=wide.cap,
        reused=static.hits,scope='current_refinement_exact_robot_tool_q7')
    summary['peer_queries']=fleet['peer_queries']=dict(evaluated=info.misses,reused=info.hits,
        total=info.misses+info.hits,scope='current_refinement_all_trials')
    from .fleet_export import execution_summary
    if not fleet['report']['passed']:
        raise ValueError('Final fleet clock failed clearance review')
    summary.update(execution_summary(fleet['paths']))
    check=validate_assignments(summary['scheduled_assignments'],curves,bases,policy)
    rows=check['assignments']
    summary['ownership_summary']=fleet['ownership_summary']=dict(
        mode=policy['mode'],constraint_id=policy['constraint_id'],checked=len(rows),
        cross_side=sum(x['is_cross_side'] for x in rows),mixed=sum(x['mixed_curve'] for x in rows))
    summary['base_windows']=fleet['base_windows']=dict(
        launch=initial_pairs,final=base_windows(fleet['paths'],physical,geo.geometry))
    if sorted([row['seam_id'] for row in summary['scheduled_assignments']]+fleet['pending'])!=sorted(ids):
        raise ValueError('Final schedule does not match requested tasks')
    _save(out/'fleet.json',fleet)
    summary['fleet_sha256']=sha256((out/'fleet.json').read_bytes()).hexdigest()
    return dict(summary,status='partial' if fleet['pending'] else 'complete',
                verified_count=len(ids)-len(fleet['pending']),pending=fleet['pending'],
                joint_verified=not fleet['pending'],report=fleet['report'])
