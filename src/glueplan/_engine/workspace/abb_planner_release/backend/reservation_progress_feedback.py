"""Bounded monotone progress repair against real timed reservations.

Processing paths remain indivisible. A failed relative motion is repaired by
holding at a preceding original gun-off node; the selected processing starts
may translate together, but their relative offsets are retained.
"""
from copy import deepcopy
from itertools import combinations
from math import ceil
from compose_current_execution import compose_execution
from shared_route_common_time import _state, fingerprint, expected_pair_checks
from prepare_phase_boundary_wait_feedback import processing_intervals


def signature(delays, waits):
    return fingerprint(dict(start_delays_s=delays, air_node_waits_s=waits))


def original_events(components, profile, trial):
    return compose_execution(components, [], profile, start_delays_s=trial['start_delays_s'],
        air_node_waits_s=trial.get('air_node_waits_s', {}), events_only=True)['original_events']


def _nodes(events, robot):
    return sorted([e for e in events if e['robot_id']==robot and
        e['event_code']=='PATH_SAMPLE' and 'air_source_node_index' in e],
        key=lambda e:(e['time_s'],e['sequence']))


def wait_timing_changes(node_sequences,target_sequences,before,after):
    """Exact timing deltas for unchanged motions and changed gun-off holds.

    Event order, rather than timestamp comparison, disambiguates an air
    endpoint and a process start occurring in the same physical step.
    """
    completion={};targets={}
    for robot in set(before)|set(after):
        completion[robot]=0.;targets[robot]=0.
        old=before.get(robot,{});new=after.get(robot,{})
        for owner in set(old)|set(new):
            for index in set(old.get(owner,{}))|set(new.get(owner,{})):
                delta=new.get(owner,{}).get(index,0.)-old.get(owner,{}).get(index,0.)
                if abs(delta)<=1e-12:continue
                sequence=node_sequences[robot,owner,int(index)]
                completion[robot]+=delta
                if robot in target_sequences and sequence<target_sequences[robot]:targets[robot]+=delta
    return completion,targets


def proposed_repairs(components, profile, trial, target, *, cmax_upper_s, only_yielding_robot=None,
                     gate_policy='hybrid',checkpoint=lambda:None):
    """Finite actual-node/disjunctive-precedence choices, not task-ID rules."""
    if gate_policy not in ('local_progress','phase_boundary','hybrid'):
        raise ValueError('Unknown actual-air-gate policy')
    checkpoint()
    witness=trial['pair_result']['witness'];events=original_events(components,profile,trial)
    target_times={r:next(e['time_s'] for e in events if e['robot_id']==r and
        e['seam_id']==v['task_id'] and e['event_code']=='DISPENSE_START') for r,v in target.items()}
    target_sequences={r:next(e['sequence']for e in events if e['robot_id']==r and
        e['seam_id']==v['task_id']and e['event_code']=='DISPENSE_START')for r,v in target.items()}
    node_sequences={(e['robot_id'],e['owner_id'],e['air_source_node_index']):e['sequence']for e in events
        if e['event_code']=='PATH_SAMPLE'and'air_source_node_index'in e}
    baseline={r:v['seed_process_start_s']
        for r,v in target.items()}
    finishes={e['robot_id']:e['time_s'] for e in events if e['event_code']=='EXECUTION_END'}
    # Preserve the more critical remaining chain; the shorter chain yields first.
    sides=sorted(('a','b'),key=lambda s:(finishes[witness['robot_'+s]],witness['robot_'+s]))
    for side in sides:
        checkpoint()
        peer_side='b' if side=='a' else 'a';robot=witness['robot_'+side];peer=witness['robot_'+peer_side]
        if only_yielding_robot is not None and robot != only_yielding_robot:continue
        own=witness['state_'+side];other=witness['state_'+peer_side]
        if other['owner_id'].startswith('@terminal:'):continue
        nodes=[e for e in _nodes(events,robot) if e['time_s']<witness['time_s']-1e-9]
        if not nodes:continue
        current=[e for e in nodes if e['owner_id']==own['owner_id']]
        latest=current[-1] if current else nodes[-1]
        # Actual boundaries plus the immediate predecessor of the witnessed edge.
        chosen=list(reversed(current)) if current else [latest]
        if current:chosen.append(current[0])
        boundaries=[e for e in nodes if e['air_source_node_index']==0]
        chosen.extend(reversed(boundaries[-3:]))
        # A conflict at an existing hold need not introduce more delay. Move
        # that hold upstream first. Earlier transfer boundaries can delay a
        # preceding task, but selected downstream targets and completion stay
        # unchanged. Their new occupancy still requires the full pair check.
        local_waits=trial.get('air_node_waits_s',{}).get(robot,{}).get(latest['owner_id'],{})
        held_index=latest['air_source_node_index']
        held_wait=local_waits.get(str(held_index),0.)
        if held_wait>0 and own['owner_id']==f"air_wait:{latest['owner_id']}:{held_index}":
            earlier=[e for e in nodes if e['owner_id']==latest['owner_id']and e['air_source_node_index']<held_index]
            # Preserve an endpoint/interior frontier without enumerating a
            # time grid or introducing new poses. The neural ranker orders it.
            indices=sorted({round(i*(len(earlier)-1)/7)for i in range(8)})if earlier else []
            relocation_nodes=[earlier[index]for index in indices]
            relocation_nodes.extend(e for e in reversed(boundaries[-4:])if e['owner_id']!=latest['owner_id'])
            for gate_rank,node in enumerate(relocation_nodes):
                checkpoint()
                key=node['owner_id'],node['air_source_node_index']
                waits=deepcopy(trial['air_node_waits_s']);waits[robot][latest['owner_id']].pop(str(held_index))
                local=waits[robot].setdefault(key[0],{});local[str(key[1])]=local.get(str(key[1]),0.)+held_wait
                numeric=compose_execution(components,[],profile,start_delays_s=trial['start_delays_s'],
                    air_node_waits_s=waits,events_only=True)
                starts={r:next(e['time_s']for e in numeric['original_events']if e['robot_id']==r and
                    e['seam_id']==v['task_id']and e['event_code']=='DISPENSE_START')for r,v in target.items()}
                if numeric['Cmax_s']>cmax_upper_s+1e-9 or any(abs(starts[r]-target_times[r])>1e-7 for r in target):continue
                overlap=sum(b-a for a,b in processing_intervals(numeric['original_events'],target))
                if overlap<=1e-9:continue
                yield dict(start_delays_s=deepcopy(trial['start_delays_s']),air_node_waits_s=waits,
                    repair_source=dict(type='monotone_reservation_progress_feedback',variant='relocate_existing_hold',
                        actual_parent_clock_sha256=trial['clock_sha256'],actual_counterexample=witness,
                        yielding_robot=robot,reserved_robot=peer,wait_owner=key[0],wait_node=key[1],
                        original_wait_owner=latest['owner_id'],original_wait_node=held_index,
                        moved_existing_wait_s=held_wait,extra_wait_s=0.,
                        synchronization_gates=[],common_target_shift_s=0.,numeric_Cmax_s=numeric['Cmax_s'],
                        numeric_processing_overlap_s=overlap,gate_rank=gate_rank,
                        unchanged_processing_and_original_air_segments=True,full_roster_pairs_required=True))
        if gate_policy=='phase_boundary':
            chosen=([current[0]]if current else[])+list(reversed(boundaries[-3:]))+[latest]
        elif gate_policy=='hybrid':
            chosen=([current[0]]if current else[])+list(reversed(boundaries[-3:]))+chosen
        ends=sorted({e['time_s'] for e in events if e['robot_id']==peer and
            e['time_s']>=witness['time_s'] and e['event_code'] in ('DISPENSE_END','AIR_MOVE_END')})
        release=[max(e['time_s'] for e in events if e['robot_id']==peer and e['owner_id']==other['owner_id'])]
        release.extend(ends[:2])
        release_references=[]
        for end in sorted(set(release)):
            matches=[e for e in events if e['robot_id']==peer and e['time_s']==end and
                e['event_code']in('DISPENSE_END','AIR_MOVE_END','WAIT_END')]
            event=next((e for e in matches if e['owner_id']==other['owner_id']),matches[0]if matches else None)
            if event is not None:release_references.append(dict(kind='phase_end',robot_id=peer,
                owner_id=event['owner_id'],event_code=event['event_code'],time_s=end))
        # One finite probe on the actual opposing air path, never a new pose.
        following=[e for e in _nodes(events,peer)if e['owner_id']==other['owner_id']and e['time_s']>witness['time_s']+1e-9]
        if following:
            anchor=following[0];index=anchor['air_source_node_index']
            matches=[e for e in _nodes(events,peer)if e['owner_id']==anchor['owner_id']and e['air_source_node_index']==index]
            if len(matches)!=1:raise ValueError('Original peer release node is not unique')
            wait_owner=f"air_wait:{anchor['owner_id']}:{index}"
            wait_ends=[e['time_s']for e in events if e['robot_id']==peer and e['owner_id']==wait_owner and e['event_code']=='WAIT_END']
            if len(wait_ends)>1:raise ValueError('Original peer release-node wait is not unique')
            departure=wait_ends[0]if wait_ends else anchor['time_s']
            if not any(r['owner_id']==anchor['owner_id']and r['time_s']==departure for r in release_references):
                release_references.append(dict(kind='original_air_node',robot_id=peer,owner_id=anchor['owner_id'],
                    air_source_node_index=index,event_code='PATH_SAMPLE',q7=deepcopy(anchor['q7']),tool_symbol=anchor['tool_symbol'],
                    source_sequence=anchor['sequence'],source_arrival_s=anchor['time_s'],time_s=departure))
        if not release_references:continue
        if gate_policy=='phase_boundary':
            release_references=[r for r in release_references if r['kind']=='phase_end']
        release_references.sort(key=lambda r:((r['kind']!='phase_end')if gate_policy=='hybrid'else False,
            r['time_s'],r['kind'],r['owner_id']))
        # Optimistic bound only: rebasing old waits preserves their total;
        # actual extra still uses each selected gate's departure below.
        latest_available=latest['time_s']+trial.get('air_node_waits_s',{}).get(robot,{}).get(latest['owner_id'],{}).get(str(latest['air_source_node_index']),0.)
        minimum_extra=ceil(max(0.,min(r['time_s']for r in release_references)+.025-latest_available-1e-10)/.025)*.025
        if finishes[robot]+minimum_extra>cmax_upper_s+1e-9:continue
        seen=set()
        for node in chosen:
            checkpoint()
            key=(node['owner_id'],node['air_source_node_index'])
            if key in seen:continue
            seen.add(key)
            for release_reference in release_references:
                checkpoint()
                end=release_reference['time_s']
                waits=deepcopy(trial.get('air_node_waits_s',{}));local=waits.setdefault(robot,{}).setdefault(key[0],{})
                preexisting_wait=local.get(str(key[1]),0.)
                moved=0.
                if key[0]==latest['owner_id']:
                    for n in list(local):
                        if key[1]<=int(n)<=latest['air_source_node_index']:
                            moved+=local.pop(n)
                base_wait=local.get(str(key[1]),0.)+moved
                departure_before_extra=node['time_s']+base_wait
                extra=ceil(max(0.,end+.025-departure_before_extra-1e-10)/.025)*.025
                # Moving existing waits preserves their total. This arm must
                # therefore finish at least `extra` later, before any further
                # synchronization. Reject that bound before composing events.
                if finishes[robot]+extra>cmax_upper_s+1e-9:continue
                local[str(key[1])]=base_wait+extra
                completion_delta,target_delta=wait_timing_changes(node_sequences,target_sequences,
                    trial.get('air_node_waits_s',{}),waits)
                times={r:t+target_delta.get(r,0.)for r,t in target_times.items()}
                shift=max(times[r]-baseline[r]for r in target)
                # Restoring the selected process offsets adds this much wait
                # to every affected chain, regardless of which air node holds.
                # The bound can therefore reject all gate choices together.
                additional={r:max(0.,baseline[r]+shift-times[r])for r in target}
                if max(t+completion_delta.get(r,0.)+additional.get(r,0.)for r,t in finishes.items())>cmax_upper_s+1e-9:continue
                # Choose finite latest-arrival/start gates. No off-path pose is introduced.
                for gate_rank in (0,1,2):
                    checkpoint()
                    aligned=deepcopy(waits);gates=[];possible=True
                    for r in target:
                        added=additional[r]
                        if added<1e-8:continue
                        t=target_times[r]
                        eligible=[e for e in _nodes(events,r)if e['time_s']<=t+1e-9]
                        incoming=[e for e in eligible if e['seam_id']==target[r]['task_id']]
                        boundary=[e for e in eligible if e['air_source_node_index']==0]
                        choices=([incoming[-1],incoming[0]] if incoming else [])+list(reversed(boundary[:-1]))
                        unique=[];keys=set()
                        for e in choices:
                            k=e['owner_id'],e['air_source_node_index']
                            if k not in keys:unique.append(e);keys.add(k)
                        if gate_rank>=len(unique):possible=False;break
                        gate=unique[gate_rank];loc=aligned.setdefault(r,{}).setdefault(gate['owner_id'],{})
                        n=str(gate['air_source_node_index']);loc[n]=loc.get(n,0.)+added
                        gates.append(dict(robot_id=r,owner_id=gate['owner_id'],node=int(n),added_s=added))
                    if not possible:continue
                    numeric=compose_execution(components,[],profile,start_delays_s=trial['start_delays_s'],
                        air_node_waits_s=aligned,events_only=True)
                    # Synchronization may not undo the intended departure precedence.
                    final_events=numeric['original_events'];wait_owner=f'air_wait:{key[0]}:{key[1]}'
                    departures=[e['time_s']for e in final_events if e['robot_id']==robot and
                        e['owner_id']==wait_owner and e['event_code']=='WAIT_END']
                    if not departures:
                        departures=[e['time_s']for e in _nodes(final_events,robot)if
                            e['owner_id']==key[0]and e['air_source_node_index']==key[1]]
                    if release_reference['kind']=='original_air_node':
                        index=release_reference['air_source_node_index'];owner=release_reference['owner_id']
                        anchors=[e for e in _nodes(final_events,peer)if e['owner_id']==owner and e['air_source_node_index']==index]
                        if len(anchors)!=1:raise ValueError('Synchronized peer release node is not unique')
                        anchor=anchors[0]
                        if anchor['q7']!=release_reference['q7']or anchor['tool_symbol']!=release_reference['tool_symbol']:
                            raise ValueError('Synchronized peer release-node geometry changed')
                        wait_ends=[e['time_s']for e in final_events if e['robot_id']==peer and
                            e['owner_id']==f'air_wait:{owner}:{index}'and e['event_code']=='WAIT_END']
                        if len(wait_ends)>1:raise ValueError('Synchronized peer release-node wait is not unique')
                        peer_release=wait_ends[0]if wait_ends else anchor['time_s']
                    else:
                        peer_release=max(e['time_s']for e in final_events if e['robot_id']==peer and
                            e['owner_id']==release_reference['owner_id']and e['event_code']==release_reference['event_code'])
                    departure=max(departures)
                    if departure<peer_release+.025-1e-9:continue
                    windows=processing_intervals(numeric['original_events'],target)
                    four=sum(b-a for a,b in windows)
                    if numeric['Cmax_s']>cmax_upper_s+1e-9 or four<=1e-9:continue
                    starts={r:next(e['time_s'] for e in numeric['original_events']if e['robot_id']==r and
                        e['seam_id']==v['task_id']and e['event_code']=='DISPENSE_START')for r,v in target.items()}
                    shifts=[starts[r]-baseline[r]for r in target]
                    if max(shifts)-min(shifts)>1e-7:raise ValueError('Selected processing offsets changed')
                    yield dict(start_delays_s=deepcopy(trial['start_delays_s']),air_node_waits_s=aligned,
                        repair_source=dict(type='monotone_reservation_progress_feedback',
                            actual_parent_clock_sha256=trial['clock_sha256'],actual_counterexample=witness,
                            yielding_robot=robot,reserved_robot=peer,wait_owner=key[0],wait_node=key[1],
                            extra_wait_s=extra,synchronization_gates=gates,
                            release_reference=deepcopy(release_reference),peer_release_before_sync_s=end,
                            preexisting_wait_at_selected_node_s=preexisting_wait,moved_existing_wait_s=moved,
                            base_wait_after_move_s=base_wait,wait_departure_before_extra_s=departure_before_extra,
                            wait_departure_after_sync_s=departure,peer_release_after_sync_s=peer_release,
                            departure_precedence_satisfied=True,
                            common_target_shift_s=shifts[0],numeric_Cmax_s=numeric['Cmax_s'],
                            numeric_processing_overlap_s=four,gate_rank=gate_rank,
                            unchanged_processing_and_original_air_segments=True,
                            full_roster_pairs_required=True))


def balanced_proposed_repairs(components,profile,parent,targets,*,cmax_upper_s,attempts,proposal_ranker=None,
                              checkpoint=lambda:None):
    """Same actual wait proposals; balance witness sides before descending."""
    from itertools import islice
    witness=parent['pair_result']['witness'];parent_key=parent['clock_sha256']
    robots=[witness['robot_a'],witness['robot_b']]
    events=original_events(components,profile,parent)
    times={(r,e['owner_id'],e['air_source_node_index']):e['time_s']
        for r in robots for e in _nodes(events,r)}
    generators={r:iter(proposed_repairs(components,profile,parent,targets,
        cmax_upper_s=cmax_upper_s,only_yielding_robot=r,checkpoint=checkpoint))for r in robots}
    buffers={r:list(islice(generators[r],8))for r in robots}
    def rank(proposal):
        checkpoint()
        source=proposal['repair_source'];r=source['yielding_robot']
        at=times[(r,source['wait_owner'],source['wait_node'])]
        risk=(proposal_ranker(components,parent,proposal)['collision_risk_score']if proposal_ranker is not None else 0.)
        return (source['numeric_Cmax_s']-parent['Cmax_s'],risk,max(0.,witness['time_s']-at),
            source['extra_wait_s'],source['gate_rank'],source['wait_node'])
    while any(buffers.values()):
        checkpoint()
        for r in robots:buffers[r].sort(key=rank)
        possible=[r for r in robots if buffers[r]]
        chosen=min(possible,key=lambda r:(attempts.get(parent_key,{}).get(r,0),rank(buffers[r][0]),r))
        proposal=buffers[chosen].pop(0);source=proposal['repair_source']
        source.update(branch_policy='balanced_actual_witness_sides',
            parent_side_attempts_before=dict(attempts.get(parent_key,{})),
            predicted_Cmax_increment_s=rank(proposal)[0],backtrack_time_s=rank(proposal)[2])
        yield proposal
        # The consumer must inspect this already-ranked candidate before a
        # potentially long scan for the next feasible numerical proposal.
        next_item=next(generators[chosen],None)
        if next_item is not None:buffers[chosen].append(next_item)


def ranked_arrival_repairs(components,parent,proposals,*,attempts,proposal_ranker,checkpoint=lambda:None):
    """Score actual arrival/compensating holds with the shared temporal policy.

    Arrival generation already bounds this finite family. Keep every proposal
    and the consumer's witness-side service counts; no network score admits it.
    """
    if proposal_ranker is None:
        yield from proposals
        return
    pending=[]
    for index,proposal in enumerate(proposals):
        checkpoint()
        score=proposal_ranker(components,parent,proposal)
        proposal['repair_source']['temporal_neural_ranking']=score
        pending.append((index,proposal,score['collision_risk_score']))
    while pending:
        checkpoint()
        served=attempts.get(parent['clock_sha256'],{})
        selected=min(range(len(pending)),key=lambda i:(
            served.get(pending[i][1]['repair_source']['yielding_robot'],0),
            pending[i][1]['predicted_Cmax_s'],pending[i][2],pending[i][0]))
        _,proposal,_=pending.pop(selected)
        yield proposal


def reject_hold_conflicts(components,profile,proposal,oracle,record,*,period_s=.1):
    """Fast rejection only. Passing this screen never confers acceptance."""
    raw=compose_execution(components,[],profile,start_delays_s=proposal['start_delays_s'],
        air_node_waits_s=proposal['air_node_waits_s'],wait_events_only=True)
    chains={r:c['original_clock_nodes']for r,c in raw['command_chains'].items()}
    times={r:[e['time_s']for e in v]for r,v in chains.items()}
    # Inspect learned high-risk reservations first. These are actual candidate
    # states, not predictions used as collision answers. A clear forecast never
    # replaces any ordinary hold sample or original peer command node.
    forecasts=(proposal.get('repair_source',{}).get('temporal_neural_ranking')or{}).get('forecast_pair_checks',[])
    if forecasts:
        starts={};intervals={}
        for event in sorted(raw['original_events'],key=lambda e:(e['time_s'],e['sequence'])):
            if not event['owner_id'].startswith('air_wait:'):continue
            key=event['robot_id'],event['owner_id']
            if event['event_code']=='WAIT_START':starts[key]=event['time_s']
            elif event['event_code']=='WAIT_END':intervals.setdefault(key,[]).append((starts[key],event['time_s']))
        ranking=proposal['repair_source']['temporal_neural_ranking']
        shifted=ranking.get('relocated_motion')
        inspected_motion_pairs=set()
        checked=set()
        for prediction in forecasts:
            a,b=prediction['robot_a'],prediction['robot_b'];at=prediction['time_s']
            if a not in chains or b not in chains or a==b:continue
            # At most one extra native query per pair, in descending risk
            # order. A moving-arm witness cannot be reused as a held pose.
            if (shifted and ranking['yielding_robot'] in (a,b)
                    and shifted['release_s']<at<shifted['rejoin_s']
                    and (a,b) not in inspected_motion_pairs):
                inspected_motion_pairs.add((a,b))
                sa,sb=_state(chains[a],at,times[a]),_state(chains[b],at,times[b])
                answer=oracle(a,sa,b,sb)
                row=dict(time_s=at,robot_a=a,robot_b=b,state_a=sa,state_b=sb,answer=answer,
                    inspection_order='relocated_motion_forecast',predicted_collision_risk=prediction['collision_risk_score'])
                record(row)
                if answer['status']!='clear':
                    return dict(status='relocated_motion_conflict',witness=row,screening_only=True,all_pairs_checked=False)
                continue
            for (held,owner),spans in intervals.items():
                if held not in(a,b):continue
                span=next(((left,right)for left,right in spans if left<=at<=right),None)
                if span is None or(a,b,at,held)in checked:continue
                checked.add((a,b,at,held))
                sa,sb=_state(chains[a],at,times[a]),_state(chains[b],at,times[b])
                own=sa if held==a else sb
                if own['glue_on']or own['phase']!='hold':continue
                answer=oracle(a,sa,b,sb);row=dict(time_s=at,robot_a=a,robot_b=b,
                    state_a=sa,state_b=sb,answer=answer,inspection_order='neural_forecast_first',
                    predicted_collision_risk=prediction['collision_risk_score']);record(row)
                if answer['status']!='clear':return dict(status='hold_screen_conflict',witness=row,
                    held_robot=held,hold_owner=owner,hold_interval_s=list(span),
                    screening_only=True,all_pairs_checked=False)
    holds={}
    for e in sorted(raw['original_events'],key=lambda e:(e['time_s'],e['sequence'])):
        if not e['owner_id'].startswith('air_wait:'):continue
        key=e['robot_id'],e['owner_id']
        if e['event_code']=='WAIT_START':holds[key]=e
        elif e['event_code']=='WAIT_END':
            start=holds[key];robot=e['robot_id'];t=start['time_s']
            count=max(1,ceil((e['time_s']-t)/period_s))
            # Actual original peer nodes are included as well as the rejection grid.
            samples={t+(e['time_s']-t)*i/count for i in range(count+1)}
            for peer in chains:
                if peer!=robot:samples.update(v for v in times[peer]if t<=v<=e['time_s'])
            for at in sorted(samples):
                own=_state(chains[robot],at,times[robot])
                for peer in sorted(chains):
                    if peer==robot:continue
                    a,b=sorted((robot,peer));states={robot:own,peer:_state(chains[peer],at,times[peer])}
                    answer=oracle(a,states[a],b,states[b]);row=dict(time_s=at,robot_a=a,robot_b=b,
                        state_a=states[a],state_b=states[b],answer=answer);record(row)
                    if answer['status']!='clear':return dict(status='hold_screen_conflict',witness=row,
                        held_robot=robot,hold_owner=start['owner_id'],hold_interval_s=[t,e['time_s']],
                        screening_only=True,all_pairs_checked=False)
    return dict(status='hold_screen_clear',screening_only=True,all_pairs_checked=False)


def _reused_actual_hold_rejection(components,profile,proposal,oracle,holds):
    """Reuse only a witnessed rejection, within this fixed-oracle invocation.

    A held interval is never declared safe from this memory. The original
    failure instant must still lie in the current hold, and both actual q/tool
    states must match exactly. Other times or motions go to the normal check.
    Caller-supplied history must have the same verified physical/profile
    binding. The current oracle must still contain the exact failed pair.
    """
    if not holds:return None
    if oracle.profile.profile_id!=profile.profile_id:raise ValueError('Hold-memory profile mismatch')
    raw=compose_execution(components,[],profile,start_delays_s=proposal['start_delays_s'],
        air_node_waits_s=proposal['air_node_waits_s'],events_only=True)
    intervals={};starts={}
    for event in sorted(raw['original_events'],key=lambda e:(e['time_s'],e['sequence'])):
        key=event['robot_id'],event['owner_id']
        if not key[1].startswith('air_wait:'):continue
        if event['event_code']=='WAIT_START':starts[key]=event['time_s']
        elif event['event_code']=='WAIT_END':intervals.setdefault(key,[]).append((starts[key],event['time_s']))
    chains={r:v['original_clock_nodes']for r,v in raw['command_chains'].items()}
    times={r:[e['time_s']for e in nodes]for r,nodes in chains.items()}
    for previous in holds:
        failure=previous['result'];w=failure.get('witness',{});answer=w.get('answer',{})
        if failure.get('status')!='hold_screen_conflict'or answer.get('status')!='conflict':continue
        if answer.get('source')!='original_link_nozzle_geometry'or answer.get('threshold_m')!=oracle.threshold:continue
        held=failure['held_robot'];at=w['time_s']
        if not any(a<=at<=b for a,b in intervals.get((held,failure['hold_owner']),[])):continue
        current={side:_state(chains[w['robot_'+side]],at,times[w['robot_'+side]])for side in ('a','b')}
        if any(current[s]['tool_symbol']!=w['state_'+s]['tool_symbol']or
            tuple(current[s]['q7'])!=tuple(w['state_'+s]['q7'])for s in ('a','b')):continue
        own=current['a'if w['robot_a']==held else'b']
        if own['glue_on']or own['phase']!='hold':continue
        key=(w['robot_a'],current['a']['tool_symbol'],tuple(current['a']['q7']),
            w['robot_b'],current['b']['tool_symbol'],tuple(current['b']['q7']))
        cached=oracle.results.get(key,{})
        if cached.get('status')!='conflict'or cached.get('threshold_m')!=oracle.threshold or cached.get('source')!='original_link_nozzle_geometry':continue
        return dict(status='known_actual_hold_conflict',source_hold_screen_index=previous['candidate_index'],
            witness=dict(w,state_a=current['a'],state_b=current['b'],answer=deepcopy(cached)),
            screening_only=True,all_pairs_checked=False,accepted=False,joint_verified=False,
            profile_id=profile.profile_id,execution_component_run_id=components['run_id'],
            source_hold_history_reference=previous.get('history_reference'),
            same_verified_geometry_context=True,exact_current_q_and_tools=True)
    return None



def schedule_reserved_processing_feedback(components,profile,oracle,*,seed_trial,selected_tasks,
        incumbent=None,makespan_bound_s=None,previous_trials=(),initial_branch_attempts=None,initial_hold_screens=(),pending_hold_checkpoint=None,pending_pair_checkpoint=None,
        initial_arrival_checks=(),on_arrival_result=None,max_candidates=6,max_hold_screens=48,
        minimum_all_robot_processing_overlap_s=1.,max_new_queries=240000,max_wall_s=480.,
        on_record=None,on_candidate=None,on_hold_candidate=None,optimization_deadline_s=None,proposal_ranker=None):
    """Repair an actual processing-window conflict, with or without a feasible clock.

    The caller injects an actual failed trial and a locally checked processing
    group. Idle arms remain on the full clock. No task, posture or delay is embedded here.
    If repair is incomplete, retain an available same-input incumbent; a new
    task sequence with no incumbent remains explicitly unverified.
    A pending hold resumes its saved proposal before normal balanced selection;
    its saved counted attempt is not charged again. It is rechecked from the
    hold start through the ordinary oracle, which can reuse exact cached pairs.
    """
    from time import perf_counter
    from schedule_current_execution import check_pairs
    from math import isfinite
    configured_ranker=proposal_ranker
    if getattr(proposal_ranker,'disabled_reason',None):
        proposal_ranker=None
    started=perf_counter();initial_queries=oracle.queries;initial_reused=oracle.reused
    def optimization_finished():
        return optimization_deadline_s is not None and perf_counter()>=optimization_deadline_s
    robots=set(components['robot_chains'])
    processing_robots={r for r,chain in components['robot_chains'].items()if chain}
    if robots!=set(profile.robot_ids):raise ValueError('Execution chains must cover the complete current robot roster')
    if len(processing_robots)<2 or set(selected_tasks)!=processing_robots:
        raise ValueError('An actual processing target for every active task chain is required')
    required=float(minimum_all_robot_processing_overlap_s)
    if not isfinite(required)or required<=0:raise ValueError('Common processing constraint must be positive')
    old=proof=oldclock=None
    if incumbent is not None:
        old=incumbent['execution'];proof=incumbent['pair_result'];oldclock=old['common_clock']
        if not(proof['pair_schedule_verified']and proof['selected_clock_sha256']==oldclock['clock_sha256']and
            proof['selected_pair_result']['all_pairs_checked']and
            proof['selected_pair_result']['checked_pairs']==expected_pair_checks(oldclock,profile.robot_ids)and
            old['execution_component_run_id']==components['run_id']and oldclock['profile_id']==profile.profile_id):
            raise ValueError('Fallback is not a complete same-input incumbent')
        completion_bound=oldclock['Cmax_s']
    else:
        if makespan_bound_s is None or not isfinite(makespan_bound_s)or makespan_bound_s<=0:
            raise ValueError('A finite positive completion bound is required without an incumbent')
        completion_bound=float(makespan_bound_s)
    if seed_trial['pair_result']['status']!='conflict':raise ValueError('Actual failure evidence is required')
    events=original_events(components,profile,seed_trial);targets=deepcopy(selected_tasks)
    expected={op['task_id'] for chain in components['robot_chains'].values()for op in chain}
    if len(expected)!=sum(map(len,components['robot_chains'].values())):raise ValueError('Duplicated processing tasks')
    for robot,task in targets.items():
        if not any(op['task_id']==task['task_id']for op in components['robot_chains'][robot]):
            raise ValueError('Selected processing task is not executed by the stated robot')
        task.setdefault('seed_process_start_s',next(e['time_s']for e in events if e['robot_id']==robot and
            e['seam_id']==task['task_id']and e['event_code']=='DISPENSE_START'))
    # A retained failure must reproduce on these exact original motions.
    chains=compose_execution(components,[],profile,start_delays_s=seed_trial['start_delays_s'],
        air_node_waits_s=seed_trial.get('air_node_waits_s',{}),events_only=True)['command_chains']
    witness=seed_trial['pair_result']['witness']
    for side in ('a','b'):
        r=witness['robot_'+side];nodes=chains[r]['original_clock_nodes'];state=_state(nodes,witness['time_s'],[e['time_s']for e in nodes])
        if state['tool_symbol']!=witness['state_'+side]['tool_symbol']or max(abs(a-b)for a,b in zip(state['q7'],witness['state_'+side]['q7']))>1e-10:
            raise ValueError('Counterexample does not reproduce on the supplied component clock')
    baseline_four=sum(b-a for a,b in processing_intervals(oldclock['original_events'],targets))if oldclock else 0.
    if pending_hold_checkpoint is not None and pending_pair_checkpoint is not None:
        raise ValueError('Only one exact pending phase can be resumed')
    pending_to_resume=deepcopy(pending_hold_checkpoint if pending_hold_checkpoint is not None else pending_pair_checkpoint)
    active_hold=None;active_pair=None;resumed_hold_count=0;resumed_pair_count=0
    branch_attempts=deepcopy(initial_branch_attempts or {})
    if pending_to_resume is not None:
        saved=pending_to_resume;proposal=saved['proposal'];parent=saved['parent']
        valid_phase=(saved.get('schema')=='reserved_processing_pending_hold/v1'and saved.get('phase')=='held_position_rejection_only'
            if pending_hold_checkpoint is not None else saved.get('schema')=='reserved_processing_pending_pair/v1'and
            saved.get('phase')in('coarse_rejection_only','complete_six_pair_check'))
        if (not valid_phase or saved['profile_id']!=profile.profile_id or
            saved['execution_component_run_id']!=components['run_id']or parent['clock_sha256']!=seed_trial['clock_sha256']or
            signature(parent['start_delays_s'],parent.get('air_node_waits_s',{}))!=
                signature(seed_trial['start_delays_s'],seed_trial.get('air_node_waits_s',{}))or
            proposal['repair_source']['actual_parent_clock_sha256']!=parent['clock_sha256']or
            saved['proposal_timing_signature']!=signature(proposal['start_delays_s'],proposal['air_node_waits_s'])):
            raise ValueError('Pending phase does not match the exact supplied parent/component/profile')
        if type(saved['branch_attempt_counted'])is not bool:raise ValueError('Pending branch-count state must be explicit')
        if initial_branch_attempts is not None and branch_attempts!=saved['branch_attempts']:
            raise ValueError('Pending hold branch ledger was changed')
        branch_attempts=deepcopy(saved['branch_attempts'])
        if saved['branch_attempt_counted']and branch_attempts.get(parent['clock_sha256'],{}).get(proposal['repair_source']['yielding_robot'],0)<1:
            raise ValueError('Counted pending branch is absent from its ledger')
    trials=[];holds=[];known_rejection_skips=[]
    arrival_checks=deepcopy(list(initial_arrival_checks))
    queue=deepcopy(pending_to_resume.get('remaining_queue',[]))if pending_to_resume is not None else[seed_trial]
    generated=set(pending_to_resume.get('generated_timing_signatures',[]))if pending_to_resume is not None else set()
    seen={signature(t['start_delays_s'],t.get('air_node_waits_s',{}))for t in previous_trials}
    selected=None;selected_pair=None;reason='finite_feedback_frontier_exhausted';partial=None
    class FeedbackBudgetReached(Exception):pass
    def generation_checkpoint():
        if optimization_finished():raise FeedbackBudgetReached('optimization_budget_reached')
        if perf_counter()-started>=max_wall_s:raise FeedbackBudgetReached('wall_budget_reached')
    phase='preparation';phase_counts={};last_record=None
    def guarded(ra,sa,rb,sb):
        key=(ra,sa['tool_symbol'],tuple(sa['q7']),rb,sb['tool_symbol'],tuple(sb['q7']))
        if perf_counter()-started>=max_wall_s:raise FeedbackBudgetReached('wall_budget_reached')
        if key not in oracle.results and oracle.queries-initial_queries>=max_new_queries:
            raise FeedbackBudgetReached('new_query_budget_reached')
        return oracle(ra,sa,rb,sb)
    def record(row):
        nonlocal last_record
        phase_counts[phase]=phase_counts.get(phase,0)+1;last_record=row
        if active_hold is not None and phase=='held_position_rejection_only':active_hold['last_checked_in_phase']=deepcopy(row)
        if active_pair is not None and phase in('coarse_rejection_only','complete_six_pair_check'):
            active_pair['last_checked_in_phase']=deepcopy(row)
        if on_record:on_record(dict(row,feedback_check_scope=phase))
    def arrival_record(row):
        key=lambda value:(value['parent_clock_sha256'],value['robot_id'],value['task_id'])
        arrival_checks[:]=[value for value in arrival_checks if key(value)!=key(row)]+[deepcopy(row)]
        if on_arrival_result:on_arrival_result(row)
    try:
        while (pending_to_resume is not None or queue)and len(trials)<max_candidates and len(holds)<max_hold_screens:
            if optimization_finished():reason='optimization_budget_reached';break
            resumed=pending_to_resume;conflict_queued=False
            if resumed is not None:
                pending_to_resume=None;parent=resumed['parent'];proposals=(resumed['proposal'],)
            else:
                parent=queue.pop(0)
                from sdk_arrival_feedback import arrival_feedback_proposals
                from itertools import chain
                phase='processing_window_retained_air_feedback'
                arrival_proposals=arrival_feedback_proposals(components,profile,parent,targets,
                    makespan_bound_s=completion_bound,pair_check=guarded,on_record=record,
                    stop=lambda:optimization_finished()or perf_counter()-started>=max_wall_s or
                        oracle.queries-initial_queries>=max_new_queries,
                    history=arrival_checks,on_result=arrival_record)
                arrivals=ranked_arrival_repairs(components,parent,arrival_proposals,
                    attempts=branch_attempts,proposal_ranker=proposal_ranker,checkpoint=generation_checkpoint)
                proposals=chain(arrivals,balanced_proposed_repairs(components,profile,parent,targets,
                    cmax_upper_s=completion_bound+1e-8,attempts=branch_attempts,proposal_ranker=proposal_ranker,
                    checkpoint=generation_checkpoint))
            for proposal in proposals:
                if optimization_finished():
                    if resumed is not None:pending_to_resume=resumed
                    else:queue.insert(0,parent)
                    reason='optimization_budget_reached'
                    break
                if len(trials)>=max_candidates or len(holds)>=max_hold_screens:break
                sig=signature(proposal['start_delays_s'],proposal['air_node_waits_s'])
                if resumed is None and(sig in seen or sig in generated):continue
                generated.add(sig);phase='held_position_rejection_only'
                known=_reused_actual_hold_rejection(components,profile,proposal,oracle,tuple(initial_hold_screens)+tuple(holds))
                if known is not None:
                    known_rejection_skips.append(dict(timing_signature=sig,repair_source=proposal['repair_source'],result=known))
                    continue
                side=proposal['repair_source']['yielding_robot'];ledger=branch_attempts.setdefault(parent['clock_sha256'],{})
                if resumed is None or not resumed['branch_attempt_counted']:ledger[side]=ledger.get(side,0)+1
                active_hold=dict(schema='reserved_processing_pending_hold/v1',phase=phase,
                    parent=deepcopy(parent),proposal=deepcopy(proposal),proposal_timing_signature=sig,
                    profile_id=profile.profile_id,execution_component_run_id=components['run_id'],
                    branch_attempt_counted=True,branch_attempts=deepcopy(branch_attempts),
                    remaining_queue=deepcopy(queue),generated_timing_signatures=sorted(generated),
                    last_checked_in_phase=None,hold_replay_uses_exact_cached_answers=True)
                is_pair_resume=resumed is not None and resumed.get('schema')=='reserved_processing_pending_pair/v1'
                if is_pair_resume:
                    hold=dict(status='hold_screen_clear',resumed_exact_pair_phase=True)
                    resumed_pair_count+=1
                else:hold=reject_hold_conflicts(components,profile,proposal,guarded,record)
                active_hold=None
                h=dict(candidate_index=len(holds),timing_signature=sig,repair_source=proposal['repair_source'],result=hold)
                if resumed is not None and not is_pair_resume:
                    resumed_hold_count+=1;h['resumed_pending_hold']=True;h['branch_attempt_counted_before_resume']=resumed['branch_attempt_counted']
                holds.append(h)
                if on_hold_candidate:on_hold_candidate(h)
                if hold['status']!='hold_screen_clear':continue
                execution=compose_execution(components,[],profile,start_delays_s=proposal['start_delays_s'],
                    air_node_waits_s=proposal['air_node_waits_s']);clock=execution['common_clock']
                tasks=[e['seam_id']for e in clock['original_events']if e['event_code']=='DISPENSE_START']
                if len(tasks)!=len(expected)or set(tasks)!=expected:raise ValueError('Candidate changed processing coverage')
                four=sum(b-a for a,b in processing_intervals(clock['original_events'],targets))
                if four<required-1e-9 or not (clock['Cmax_s']<completion_bound-1e-9 or (clock['Cmax_s']<=completion_bound+1e-9 and four>baseline_four+1e-9)):continue
                phase='coarse_rejection_only';partial=execution
                if is_pair_resume and clock['clock_sha256']!=resumed['candidate_clock_sha256']:
                    raise ValueError('Pending pair clock changed before continuation')
                active_pair=dict(schema='reserved_processing_pending_pair/v1',phase=phase,
                    parent=deepcopy(parent),proposal=deepcopy(proposal),proposal_timing_signature=sig,
                    profile_id=profile.profile_id,execution_component_run_id=components['run_id'],
                    branch_attempt_counted=True,branch_attempts=deepcopy(branch_attempts),
                    remaining_queue=deepcopy(queue),generated_timing_signatures=sorted(generated),
                    candidate_clock_sha256=clock['clock_sha256'],last_checked_in_phase=None)
                before_screen=phase_counts.get(phase,0)
                screen=check_pairs(clock,guarded,screen_period_s=.1,on_record=record);pair=screen
                if screen['status']=='screen_clear':
                    phase='complete_six_pair_check';active_pair['phase']=phase
                    pair=check_pairs(clock,guarded,on_record=record)
                trial=dict(candidate_index=len(trials),phase='reserved_processing_feedback',
                    start_delays_s=proposal['start_delays_s'],air_node_waits_s=proposal['air_node_waits_s'],
                    clock_sha256=clock['clock_sha256'],Cmax_s=clock['Cmax_s'],pair_result=pair,
                    processing_overlap=dict(all_robots_processing_s=four),screen_result=screen,
                    repair_source=proposal['repair_source'],required_all_robot_processing_overlap_s=required,
                    first_feasible=pair['status']=='sampled_pair_clear',improves_incumbent=False,
                    same_processing_task_set=True,accepted=False,joint_verified=False)
                trials.append(trial)
                if pair['status']=='sampled_pair_clear'and pair['all_pairs_checked']:
                    if pair['checked_pairs']!=expected_pair_checks(clock,profile.robot_ids):raise ValueError('Incomplete full-roster pair proof')
                    if clock['Cmax_s']>completion_bound+1e-8:raise ValueError('A slower timing candidate exceeds the completion bound')
                    selected=execution;selected_pair=pair;trial['improves_incumbent']=True;reason='verified_cycle_or_processing_overlap_improvement'
                if on_candidate:on_candidate(trial,execution)
                partial=None;active_pair=None
                if selected:queue=[];break
                if pair['status']=='conflict':
                    if len(branch_attempts[parent['clock_sha256']])<2:
                        queue.insert(0,parent);queue.append(trial)
                    else:
                        queue.insert(0,trial);queue.append(parent)
                    conflict_queued=True
                    break
            if reason=='optimization_budget_reached':break
            if resumed is not None and not selected and not conflict_queued:queue.insert(0,parent)
            if selected:break
        if not selected and reason!='optimization_budget_reached':
            if len(trials)>=max_candidates:reason='candidate_budget_reached'
            elif len(holds)>=max_hold_screens:reason='hold_candidate_budget_reached'
    except FeedbackBudgetReached as error:
        reason=str(error)
        if partial is not None and on_candidate:
            on_candidate(dict(candidate_index=len(trials),phase='reserved_processing_feedback_pending',
                Cmax_s=partial['common_clock']['Cmax_s'],clock_sha256=partial['common_clock']['clock_sha256'],
                start_delays_s=partial['start_delays_s'],air_node_waits_s=partial['air_node_waits_s'],
                pair_result=dict(status='pending',all_pairs_checked=False,last_checked=last_record),
                first_feasible=False,improves_incumbent=False),partial)
    feedback=dict(method='monotone_reserved_progress_feedback',end_reason=reason,
        arrival_checks=arrival_checks,
        candidate_count=len(trials),hold_screen_count=len(holds),trials=trials,hold_screens=holds,
        pending_hold_checkpoint=(active_hold if active_hold is not None else pending_to_resume)
            if active_pair is None and (pending_to_resume is None or pending_to_resume.get('schema')=='reserved_processing_pending_hold/v1')else None,
        pending_pair_checkpoint=active_pair if active_pair is not None else
            (pending_to_resume if pending_to_resume is not None and pending_to_resume.get('schema')=='reserved_processing_pending_pair/v1'else None),
        resumed_hold_count=resumed_hold_count,resumed_pair_count=resumed_pair_count,
        initial_hold_screen_count=len(initial_hold_screens),
        retained_incumbent_clock_sha256=oldclock['clock_sha256']if oldclock else None,
        incumbent_retained=old is not None and selected is None,
        same_input_incumbent_available=old is not None,completion_bound_s=completion_bound,
        incumbent_processing_overlap_s=baseline_four,required_processing_overlap_s=required,
        processing_robot_ids=sorted(processing_robots),execution_robot_ids=sorted(robots),
        max_candidates=max_candidates,max_hold_screens=max_hold_screens,max_wall_s=max_wall_s,
        max_new_queries=max_new_queries,geometry_queries=oracle.queries-initial_queries,
        reused_pair_queries=oracle.reused-initial_reused,wall_s=perf_counter()-started,
        phase_checked_counts=phase_counts,actual_parent_side_attempts=branch_attempts,original_processing_and_motion_preserved=True,
        known_rejection_skip_count=len(known_rejection_skips),known_rejection_skips=known_rejection_skips,
        optimization_budget_exhausted=optimization_finished(),
        optimization_budget_scope='generation steps and geometry-query boundaries; native geometry calls are not preempted',
        unreachable_tasks_inferred=False,neural_proposal_ranking=(configured_ranker.summary()if configured_ranker is not None else None))
    if selected:
        return dict(status='pair_schedule_complete',method='reserved_processing_feedback',
            selected_execution=selected,selected_candidate_index=trials[-1]['candidate_index'],
            selected_clock_sha256=selected['common_clock']['clock_sha256'],selected_pair_result=selected_pair,
            pair_schedule_verified=True,trials=trials,geometry_queries=oracle.queries-initial_queries,
            reused_pair_queries=oracle.reused-initial_reused,required_all_robot_processing_overlap_s=required,
            processing_goal_met=True,reservation_progress_feedback=feedback,
            accepted=False,joint_verified=False,static_sampling_completion_required=True)
    result=dict(proof)if proof is not None else dict(status='pair_schedule_pending',
        pair_schedule_verified=False,trials=trials,accepted=False,joint_verified=False)
    result['selected_execution']=old
    result['reservation_progress_feedback']=feedback
    result['processing_goal_met']=baseline_four>=required-1e-9
    return result




def select_processing_feedback_seed(components,temporal,*,minimum_overlap_s=1.,
        prefer_shorter_cycle=False,incumbent_Cmax_s=None,attempted_choice_ids=(),
        additional_trials=(),profile=None):
    """Choose current actual failures for the active group; retain scoped attempts."""
    from hashlib import sha256
    import json
    hints=components.get('start_delay_hints_s',[]);sources=components.get('start_delay_hint_sources',[])
    choices={};attempted=set(attempted_choice_ids)
    robots=set(components['robot_chains'])
    processing_robots={r for r,chain in components['robot_chains'].items()if chain}
    if len(processing_robots)<2:return None
    if profile is not None and robots!=set(profile.robot_ids):
        raise ValueError('Execution chains must cover the complete current robot roster')
    for group in (temporal.get('trials',[]),list(additional_trials)):
        by_index={t['candidate_index']:t for t in group}
        for trial in by_index.values():
            if trial.get('phase')=='priority_reservation_stage'or trial['pair_result']['status']!='conflict':continue
            cursor=trial;visited=set();hint_index=None;local_target=None
            while cursor['candidate_index']not in visited:
                visited.add(cursor['candidate_index']);origin=cursor.get('repair_source')or{}
                local_target=origin.get('local_processing_target')
                if local_target is not None:break
                hint_index=origin.get('start_delay_hint_index')
                if hint_index is not None:break
                root=origin.get('root_candidate_index')
                if root not in by_index:break
                cursor=by_index[root]
            if local_target is not None:
                if set(local_target['tasks'])!=processing_robots:continue
                targets={}
                source_delays=trial['start_delays_s']
                for robot,task in local_target['tasks'].items():
                    op=next((o for o in components['robot_chains'][robot]if o['task_id']==task and
                        o['mode_id']==local_target['starts'][robot]['owner_id']),None)
                    if op is None:break
                    targets[robot]=dict(task_id=task,mode_id=op['mode_id'],tool_symbol=op['tool_symbol'],
                        duration_s=op['process']['time_s'][-1]-op['process']['time_s'][0],
                        process_start_s=local_target['seed_process_start_s'][robot]-source_delays[robot])
                if set(targets)!=processing_robots:continue
            else:
                if hint_index is None or not 0<=hint_index<len(hints)or hint_index>=len(sources):continue
                source=sources[hint_index]
                if source.get('type')not in('actual_processing_overlap','numeric_processing_overlap'):continue
                targets=deepcopy(source['selected_tasks']);source_delays=hints[hint_index]
            if set(targets)!=processing_robots or set(source_delays)!=robots:continue
            if not trial.get('target_processing_alignment',{}).get('relative_start_times_preserved',False):continue
            if trial.get('processing_overlap',{}).get('all_robots_processing_s',0.)<minimum_overlap_s-1e-9:continue
            # Equal-cycle candidates can improve common processing; the
            # downstream gate compares that overlap with the actual incumbent.
            if prefer_shorter_cycle and incumbent_Cmax_s is not None and trial['Cmax_s']>incumbent_Cmax_s+1e-9:continue
            valid=True
            for robot,target in targets.items():
                match=next((o for o in components['robot_chains'][robot]if o['task_id']==target['task_id']),None)
                if match is None or any(match[k]!=target[k]for k in ('mode_id','tool_symbol')):valid=False;break
                target['seed_process_start_s']=target['process_start_s']+source_delays[robot]
            if not valid:continue
            key=sha256(json.dumps(dict(run=components['run_id'],profile=components['profile_id'],
                tasks={r:{k:t[k]for k in ('task_id','mode_id','tool_symbol')}for r,t in targets.items()},
                source_start_delays=source_delays,
                target_start_s={r:t['seed_process_start_s']for r,t in targets.items()}),sort_keys=True,separators=(',',':')).encode()).hexdigest()
            if key in attempted:continue
            critical_delay=max(trial['start_delays_s'].values(),default=0.)
            if profile is not None:
                current=compose_execution(components,[],profile,start_delays_s=trial['start_delays_s'],
                    air_node_waits_s=trial.get('air_node_waits_s',{}),events_only=True)
                witness=trial['pair_result']['witness'];chains=current['command_chains']
                for side in ('a','b'):
                    robot=witness['robot_'+side];nodes=chains[robot]['original_clock_nodes']
                    state=_state(nodes,witness['time_s'],[e['time_s']for e in nodes]);original=witness['state_'+side]
                    if state['tool_symbol']!=original['tool_symbol']or max(abs(a-b)for a,b in zip(state['q7'],original['q7']))>1e-10:valid=False;break
                if not valid:continue
                starts={r:next(e['time_s']for e in current['original_events']if e['robot_id']==r and
                    e['seam_id']==t['task_id']and e['event_code']=='DISPENSE_START')for r,t in targets.items()}
                shifts=[starts[r]-t['seed_process_start_s']for r,t in targets.items()]
                if max(shifts)-min(shifts)>1e-7:continue
                four=min(starts[r]+t['duration_s']for r,t in targets.items())-max(starts.values())
                # The objective is accumulated common processing over the
                # batch. A selected positive window can be shorter than that
                # total; do not require one task group to supply it all.
                if four<=1e-9:continue
                total_four=sum(b-a for a,b in processing_intervals(current['original_events'],processing_robots))
                if total_four<minimum_overlap_s-1e-9:continue
                critical=max(chains,key=lambda r:chains[r]['completion_time_s']);critical_delay=trial['start_delays_s'][critical]
            at=trial['pair_result']['witness']['time_s'];prefix=at/max(trial['Cmax_s'],1e-9)
            score=((trial['Cmax_s'],-trial['processing_overlap']['all_robots_processing_s'],critical_delay,
                    sum(trial['start_delays_s'].values()),-prefix,trial['candidate_index'])
                if prefer_shorter_cycle else(-prefix,trial['Cmax_s'],-trial['candidate_index']))
            item=dict(trial=trial,selected_tasks=targets,start_delay_hint_index=hint_index,
                source='current_actual_full_clock_counterexample_and_processing_overlap_hints',
                original_candidate_index=trial['candidate_index'],choice_id=key,
                selection_policy='shorter_cycle_untried'if prefer_shorter_cycle else'longer_verified_prefix',
                ranking_score=list(score),acceptance_inherited=False)
            if key not in choices or score<choices[key][0]:choices[key]=(score,item)
    return min(choices.values(),key=lambda x:x[0])[1]if choices else None
