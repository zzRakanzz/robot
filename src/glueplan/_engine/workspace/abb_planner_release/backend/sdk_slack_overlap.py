"""Propose concurrent processing by using noncritical-chain timing slack.

This module only proposes delays from actual processing intervals. It does not
infer safety from timing overlap. Full motion and every robot pair must be
checked again by the geometric backend.
"""
from copy import deepcopy
from math import ceil, floor, isfinite


def _intersect(left, right):
    out=[];i=j=0
    while i<len(left) and j<len(right):
        a,b=max(left[i][0],right[j][0]),min(left[i][1],right[j][1])
        if b>a:out.append((a,b))
        if left[i][1]<right[j][1]:i+=1
        else:j+=1
    return out


def _intervals(execution):
    robots=sorted(execution['native_request']['shared_profile']['robots'])
    spans={r:[] for r in robots};opened={};ends={}
    for e in sorted(execution['common_clock']['original_events'],key=lambda v:(v['time_s'],v['sequence'])):
        r=e['robot_id'];t=e['time_s'];code=e['event_code']
        if r not in spans or not isfinite(t):raise ValueError('Invalid explicit robot event')
        if code=='DISPENSE_START':
            if r in opened:raise ValueError('Overlapping or repeated processing start')
            opened[r]=(t,e.get('seam_id'))
        elif code=='DISPENSE_END':
            if r not in opened:raise ValueError('Processing end without a start')
            start,task=opened.pop(r)
            if task!=e.get('seam_id')or t<start:raise ValueError('Mismatched processing boundaries')
            if t>start:spans[r].append((start,t))
        elif code=='EXECUTION_END':
            if r in ends:raise ValueError('Repeated execution end')
            ends[r]=t
    if opened or set(ends)!=set(robots):raise ValueError('Incomplete execution boundaries')
    return robots,spans,ends


def _processing_targets(execution,delays,windows):
    window=max(windows,key=lambda w:w[1]-w[0]);mid=sum(window)/2
    events=execution['common_clock']['original_events'];targets={}
    for robot in delays:
        extra=delays[robot]-execution['start_delays_s'].get(robot,0.)
        starts=[e for e in events if e['robot_id']==robot and e['event_code']=='DISPENSE_START'and e['time_s']+extra<=mid]
        start=max(starts,key=lambda e:e['time_s'])
        end=next(e for e in events if e['robot_id']==robot and e['event_code']=='DISPENSE_END'
            and e.get('seam_id')==start.get('seam_id')and e['time_s']>=start['time_s'])
        if not start['time_s']+extra<=mid<end['time_s']+extra:raise ValueError('Processing target does not match actual overlap')
        targets[robot]=dict(task_id=start['seam_id'],mode_id=start['owner_id'],tool_symbol=start['tool_symbol'],
            process_start_s=start['time_s']-execution['start_delays_s'].get(robot,0.),duration_s=end['time_s']-start['time_s'])
    return targets


def propose_local_processing_alignment(execution, *, completion_bound_s,
        minimum_overlap_s, quantum_s=.025, maximum_seeds=4, beam_width=8):
    """Recover common processing by holding at actual pre-process air nodes.

    Initial releases and all spatial commands stay fixed. An early arm waits
    just before a selected processing segment instead of delaying its entire
    chain. The same hold shifts its later operations, which are included in
    the completion and overlap estimates. Every proposed hold still requires
    the ordinary complete geometric admission.
    """
    if (not isfinite(completion_bound_s)or completion_bound_s<=0 or
        not isfinite(minimum_overlap_s)or minimum_overlap_s<=0 or
        not isfinite(quantum_s)or quantum_s<=0 or
        type(maximum_seeds)is not int or maximum_seeds<1 or
        type(beam_width)is not int or beam_width<1):
        raise ValueError('Positive finite timing limits and integer search budgets required')
    robots,spans,ends=_intervals(execution)
    events=execution['common_clock']['original_events']
    credits=_tail_wait_credit(execution,spans)
    credit_s={r:sum(v['available_s']for v in rows)for r,rows in credits.items()}
    def completion(robot,extra):return ends[robot]+max(0.,extra-credit_s[robot])
    options={r:[]for r in robots}
    for robot in robots:
        own=sorted((e for e in events if e['robot_id']==robot),key=lambda e:(e['time_s'],e['sequence']))
        previous=None;opened=None
        for e in own:
            if e['event_code']=='PATH_SAMPLE'and'air_source_node_index'in e and not e.get('glue_on',False):
                previous=e
            elif e['event_code']=='DISPENSE_START':
                opened=(e,previous)
            elif e['event_code']=='DISPENSE_END':
                start,node=opened
                if node is not None and e['time_s']>start['time_s']:
                    options[robot].append(dict(start=start,end=e,node=node))
    if len(robots)<2 or any(not options[r]for r in robots):return []
    bound=float(completion_bound_s);out=[];seen=set()
    # Actual processing starts provide anchors; no absolute scene time or
    # route identity is supplied by this module.
    anchors=sorted({row['start']['time_s']for rows in options.values()for row in rows})
    for at in anchors:
        beam=[({},at,float('inf'),0.)]
        for robot in sorted(robots,key=lambda r:(len(options[r]),r)):
            choices=[]
            for row in options[robot]:
                a,b=row['start']['time_s'],row['end']['time_s']
                if a>at+1e-9:continue
                offsets={max(0.,ceil((at-a-1e-10)/quantum_s)*quantum_s)}
                if b>at+1e-9:offsets.add(0.)
                for delta in offsets:
                    if completion(robot,delta)>bound+1e-9:continue
                    choices.append((delta,-(b+delta-max(at,a+delta)),row))
            choices.sort(key=lambda v:(v[0],v[1],v[2]['start']['sequence']))
            # Include both little-delay and long-window choices.
            diverse=choices[:beam_width//2]+sorted(choices,key=lambda v:(v[1],v[0]))[:beam_width]
            unique={(v[2]['start']['sequence'],v[0]):v for v in diverse}
            expanded=[]
            for partial,left,right,cost in beam:
                for delta,_,row in unique.values():
                    l=max(left,row['start']['time_s']+delta)
                    u=min(right,row['end']['time_s']+delta)
                    if u<=l+1e-9:continue
                    selected=dict(partial,**{robot:(row,delta)})
                    cmax=max(completion(r,selected[r][1])if r in selected else ends[r]for r in robots)
                    expanded.append((cmax,-(u-l),cost+delta,selected,l,u))
            expanded.sort(key=lambda v:v[:3])
            beam=[(v[3],v[4],v[5],v[2])for v in expanded[:beam_width]]
            if not beam:break
        for chosen,left,right,cost in beam:
            if set(chosen)!=set(robots)or not any(delta>0 for _,delta in chosen.values()):continue
            waits=deepcopy(execution.get('air_node_waits_s',{}));shifted={};targets={};boundaries={};withdrawals=[]
            for robot,(row,delta)in chosen.items():
                node=row['node'];start=row['start']
                if delta:
                    nodes=waits.setdefault(robot,{}).setdefault(node['air_owner_id'],{})
                    index=str(node['air_source_node_index']);nodes[index]=nodes.get(index,0.)+delta
                    remaining=delta
                    for credit in credits[robot]:
                        take=min(remaining,credit['available_s'])
                        if take<=0:break
                        waits[robot][credit['air_owner_id']][credit['air_source_node_index']]-=take
                        withdrawals.append(dict(robot_id=robot,**credit,withdrawn_s=take));remaining-=take
                shifted[robot]=[(a+(delta if a>=node['time_s']-1e-9 else 0.),
                    b+(delta if a>=node['time_s']-1e-9 else 0.))for a,b in spans[robot]]
                targets[robot]=dict(task_id=start['seam_id'],mode_id=start['owner_id'],
                    tool_symbol=start['tool_symbol'],duration_s=row['end']['time_s']-start['time_s'],
                    process_start_s=start['time_s']+delta-execution['start_delays_s'].get(robot,0.))
                boundaries[robot]=dict(task_id=start['seam_id'],air_owner_id=node['air_owner_id'],
                    air_source_node_index=node['air_source_node_index'],added_wait_s=delta,
                    process_start_s=start['time_s']+delta)
            signature=tuple(sorted((r,o,int(i),round(v,9))for r,owners in waits.items()
                for o,nodes in owners.items()for i,v in nodes.items()if v))
            if signature in seen:continue
            seen.add(signature);windows=None
            for r in robots:windows=shifted[r]if windows is None else _intersect(windows,shifted[r])
            overlap=sum(b-a for a,b in windows)
            if overlap<minimum_overlap_s-1e-9:continue
            # The protected group is the largest actual common interval,
            # which need not be the small interval used as the beam anchor.
            at=sum(max(windows,key=lambda w:w[1]-w[0]))/2.
            for robot,(chosen_row,delta)in chosen.items():
                cut=chosen_row['node']['time_s']
                row=next(row for row in options[robot]if
                    row['start']['time_s']+(delta if row['start']['time_s']>=cut-1e-9 else 0.)<=at<
                    row['end']['time_s']+(delta if row['start']['time_s']>=cut-1e-9 else 0.))
                start=row['start'];extra=delta if start['time_s']>=cut-1e-9 else 0.
                targets[robot]=dict(task_id=start['seam_id'],mode_id=start['owner_id'],tool_symbol=start['tool_symbol'],
                    duration_s=row['end']['time_s']-start['time_s'],
                    process_start_s=start['time_s']+extra-execution['start_delays_s'].get(robot,0.))
            out.append(dict(type='numeric_processing_overlap',proposal_method='local_processing_reservation',
                start_delays_s=deepcopy(execution['start_delays_s']),air_node_waits_s=waits,
                predicted_Cmax_s=max(completion(r,chosen[r][1])for r in robots),
                predicted_all_robot_processing_s=overlap,processing_windows_s=windows,
                selected_tasks=targets,local_wait_boundaries=boundaries,
                wait_credit_redistribution=withdrawals,exact_release_times=True,
                source_clock_sha256=execution['common_clock'].get('clock_sha256'),
                original_processing_geometry_preserved=True,accepted=False,joint_verified=False,
                requires_new_all_pair_check=True))
    out.sort(key=lambda p:(p['predicted_Cmax_s'],-p['predicted_all_robot_processing_s'],
        sum(v['added_wait_s']for v in p['local_wait_boundaries'].values())))
    # Different target groups explore different occupied spaces. Near-identical
    # offsets of one group must not fill the entire geometric frontier.
    groups=set();selected=[]
    for proposal in out:
        group=tuple((r,v['task_id'])for r,v in sorted(proposal['selected_tasks'].items()))
        if group in groups:continue
        groups.add(group);selected.append(proposal)
        if len(selected)>=maximum_seeds:break
    return selected


def propose_joint_phase_seeds(execution, *, minimum_overlap_s=0., quantum_s=.025,
                             maximum_seeds=6, beam_width=12,
                             minimum_seed_separation_s=1.):
    """Jointly advance or delay entire motion chains using measured event windows.

    Unlike one-chain wait reduction, an earlier release of several chains can
    preserve their relative timing while changing their relation to the other
    robots. All internal motion, nozzle choices and gun-off wait nodes remain
    unchanged. A seed is not a geometric feasibility certificate.
    """
    if (not isfinite(minimum_overlap_s) or minimum_overlap_s<0 or
        not isfinite(quantum_s) or quantum_s<=0 or
        type(maximum_seeds)is not int or maximum_seeds<1 or
        type(beam_width)is not int or beam_width<1 or
        not isfinite(minimum_seed_separation_s) or minimum_seed_separation_s<0):
        raise ValueError('Finite overlap, positive quantum and integer search budgets required')
    robots,spans,ends=_intervals(execution)
    if len(robots)<2 or any(not spans[r]for r in robots):return []
    bound=execution['common_clock']['Cmax_s']
    old={r:execution['start_delays_s'].get(r,0.)for r in robots}
    if (not isfinite(bound) or bound<max(ends.values())-1e-8 or
        any(not isfinite(v)or v<0 for v in old.values())):
        raise ValueError('Invalid complete-cycle bound or initial delay')
    base={r:ends[r]-old[r]for r in robots}
    if any(v<0 for v in base.values()):raise ValueError('Delay exceeds robot completion')
    local={r:[(a-old[r],b-old[r])for a,b in spans[r]]for r in robots}
    upper={r:max(0.,bound-base[r])for r in robots}
    anchor=max(robots,key=lambda r:(ends[r],r))
    others=sorted((r for r in robots if r!=anchor),key=lambda r:(upper[r],r))
    candidates=[];seen=set()

    def grid(value,robot):
        return sorted({max(0.,tick*quantum_s)for tick in(floor(value/quantum_s),ceil(value/quantum_s))
            if -1e-9<=tick*quantum_s<=upper[robot]+1e-9})

    for a,b in sorted(local[anchor],key=lambda w:(-(w[1]-w[0]),w[0])):
        anchor_delays=set()
        for value in(0.,old[anchor]/2,old[anchor],upper[anchor]):
            anchor_delays.update(grid(value,anchor))
        for delay in sorted(anchor_delays):
            beam=[((a+delay,b+delay),{anchor:delay})]
            for robot in others:
                expanded=[];local_seen=set()
                for (u,v),delays in beam:
                    for x,y in local[robot]:
                        for value in(0.,old[robot],u-x,(u+v-x-y)/2,v-y):
                            for offset in grid(value,robot):
                                left,right=max(u,x+offset),min(v,y+offset)
                                if right<=left+1e-9:continue
                                added=dict(delays,**{robot:offset})
                                key=tuple((r,round(t/quantum_s))for r,t in sorted(added.items()))
                                if key in local_seen:continue
                                local_seen.add(key)
                                lower=max(base[r]+added.get(r,0.)for r in robots)
                                expanded.append((lower,-(right-left),sum(added.values()),(left,right),added))
                expanded.sort(key=lambda x:(x[0],x[1],x[2],tuple(sorted(x[4].items()))))
                # Keep both short-cycle and wider-window alternatives. A narrow
                # prefix must not remove every possible all-robot intersection.
                wide=sorted(expanded,key=lambda x:(x[1],x[0],x[2]))
                chosen=[];keys=set()
                for rows in(expanded[:max(1,beam_width//2)],wide):
                    for row in rows:
                        key=tuple(sorted(row[4].items()))
                        if key in keys:continue
                        keys.add(key);chosen.append((row[3],row[4]))
                        if len(chosen)>=beam_width:break
                    if len(chosen)>=beam_width:break
                beam=chosen
                if not beam:break
            for _,delays in beam:
                if set(delays)!=set(robots):continue
                key=tuple(round(delays[r]/quantum_s)for r in robots)
                if key in seen:continue
                seen.add(key)
                cmax=max(base[r]+delays[r]for r in robots)
                windows=None
                for r in robots:
                    shifted=[(x+delays[r],y+delays[r])for x,y in local[r]]
                    windows=shifted if windows is None else _intersect(windows,shifted)
                overlap=sum(y-x for x,y in windows)
                if not windows or overlap<minimum_overlap_s-1e-9:continue
                if cmax>bound+1e-8:continue
                # A joint phase proposal must release an existing delay. The
                # ordinary slack module already supplies delay-only proposals.
                if not any(delays[r]<old[r]-quantum_s/2 for r in robots):continue
                candidates.append(dict(type='numeric_processing_overlap',
                    schema='glueplan_joint_phase_seed/v1',proposal_method='joint_event_phase_exchange',
                    robot_count=len(robots),anchor_robot_id=anchor,start_delays_s=delays,
                    air_node_waits_s=deepcopy(execution.get('air_node_waits_s',{})),
                    predicted_Cmax_s=cmax,predicted_all_robot_processing_s=overlap,
                    processing_windows_s=windows,source_clock_sha256=execution['common_clock'].get('clock_sha256'),
                    original_processing_geometry_preserved=True,original_air_wait_poses_preserved=True,
                    accepted=False,joint_verified=False,requires_new_all_pair_check=True))
    candidates.sort(key=lambda p:(p['predicted_Cmax_s'],-p['predicted_all_robot_processing_s'],
                                 sum(p['start_delays_s'].values())))
    # Preserve different release phases. Selecting only the shortest numeric
    # cycle would spend the geometric budget on nearly identical early starts.
    families={}
    width=max(quantum_s,minimum_seed_separation_s,old[anchor]/4.)
    for candidate in candidates:
        family=round(candidate['start_delays_s'][anchor]/width)
        families.setdefault(family,[]).append(candidate)
    selected=[]
    while any(families.values())and len(selected)<maximum_seeds:
        for family in families.values():
            while family:
                candidate=family.pop(0)
                if any(max(abs(candidate['start_delays_s'][r]-previous['start_delays_s'][r])for r in robots)
                       <minimum_seed_separation_s-1e-9 for previous in selected):continue
                candidate.update(selected_tasks=_processing_targets(execution,candidate['start_delays_s'],
                    candidate['processing_windows_s']),target_source='actual_selected_motion_events',
                    local_processing_geometry_verified=False)
                selected.append(candidate);break
            if len(selected)>=maximum_seeds:break
    return selected


def propose_priority_exchange_seeds(execution, *, minimum_overlap_s=0., quantum_s=.025,
                                    maximum_seeds=12, minimum_seed_separation_s=1.):
    """Exchange a pair's lead, then align its processing with the remaining arms.

    Interaction blocks come from input rail regions, with pairs used when no
    region is declared. No route, nozzle, speed or internal wait pose changes.
    Each suggestion needs the ordinary complete all-robot collision check.
    """
    if (not isfinite(minimum_overlap_s)or minimum_overlap_s<0 or
        not isfinite(quantum_s)or quantum_s<=0 or type(maximum_seeds)is not int or maximum_seeds<1 or
        not isfinite(minimum_seed_separation_s)or minimum_seed_separation_s<0):
        raise ValueError('Finite overlap, positive quantum and seed budget required')
    robots,spans,ends=_intervals(execution)
    if len(robots)<2 or any(not spans[r]for r in robots):return []
    bound=execution['common_clock']['Cmax_s'];old=execution['start_delays_s']
    if bound<max(ends.values())-1e-8:raise ValueError('Invalid completion bound')
    definitions=execution['native_request']['shared_profile']['robots']
    def group(r):return definitions[r].get('rail_region')
    base={r:ends[r]-old[r]for r in robots};seen=set();candidates=[]
    def joint(rs,delays):
        out=None
        for r in rs:
            delta=delays[r]-old[r];shifted=[(x+delta,y+delta)for x,y in spans[r]]
            out=shifted if out is None else _intersect(out,shifted)
        return out or[]
    def retain(delays,follower,leader,block,source):
        key=tuple(round(delays[r]/quantum_s)for r in robots)
        if key in seen:return
        seen.add(key);cmax=max(delays[r]+base[r]for r in robots)
        if cmax>=bound-quantum_s+1e-9:return
        windows=joint(robots,delays);duration=sum(y-x for x,y in windows)
        if not windows:return
        if duration<minimum_overlap_s-1e-9:return
        candidates.append(dict(schema='glueplan_priority_exchange_seed/v1',type='processing_anchored_priority_exchange',
            robot_count=len(robots),earlier_robot_id=follower,delayed_robot_id=leader,interaction_block=list(block),
            start_delays_s=delays,air_node_waits_s=deepcopy(execution.get('air_node_waits_s',{})),
            predicted_Cmax_s=cmax,predicted_all_robot_processing_s=duration,processing_windows_s=windows,
            anchor_source_interval_s=source,source_clock_sha256=execution['common_clock'].get('clock_sha256'),
            original_processing_geometry_preserved=True,original_air_wait_poses_preserved=True,
            accepted=False,joint_verified=False,requires_new_all_pair_check=True))
    for follower in sorted(robots,key=lambda r:(-ends[r],r)):
        for leader in robots:
            if leader==follower or old[follower]<=old[leader]+quantum_s:continue
            if group(follower)is not None and group(leader)!=group(follower):continue
            block=tuple(r for r in robots if group(r)==group(follower))if group(follower)is not None else(follower,leader)
            rest=tuple(r for r in robots if r not in block)
            a,b=spans[leader][0];leader_mid=(a+b)/2-old[leader]
            for u,v in spans[follower]:
                desired=(u+v)/2+old[leader]-old[follower]-leader_mid
                for ticks in(floor(desired/quantum_s),ceil(desired/quantum_s)):
                    delay=ticks*quantum_s
                    if delay<=old[leader]+quantum_s:continue
                    new=dict(old);new[follower]=old[leader];new[leader]=delay
                    if not rest:
                        offset=min(new.values());retain({r:new[r]-offset for r in robots},follower,leader,block,[u,v]);continue
                    block_windows=joint(block,new);rest_windows=joint(rest,new)
                    low_g=-min(new[r]for r in block);high_g=bound-max(new[r]+base[r]for r in block)
                    low_r=-min(new[r]for r in rest);high_r=bound-max(new[r]+base[r]for r in rest)
                    for x,y in rest_windows:
                        for p,q in block_windows:
                            for delta in(x-p,(x+y-p-q)/2,y-q):
                                for dt in(floor(delta/quantum_s),ceil(delta/quantum_s)):
                                    delta=dt*quantum_s
                                    lo=max(low_r,low_g-delta);hi=min(high_r,high_g-delta)
                                    dr=ceil((lo-1e-9)/quantum_s)*quantum_s
                                    if dr>hi+1e-9:continue
                                    dg=dr+delta
                                    changed={r:max(0.,new[r]+(dg if r in block else dr))for r in robots}
                                    retain(changed,follower,leader,block,[u,v])
    candidates.sort(key=lambda p:(p['predicted_Cmax_s'],-p['predicted_all_robot_processing_s'],
                                  sum(p['start_delays_s'].values()),p['earlier_robot_id']))
    families={}
    for candidate in candidates:
        families.setdefault((candidate['earlier_robot_id'],candidate['delayed_robot_id']),[]).append(candidate)
    selected=[]
    while any(families.values())and len(selected)<maximum_seeds:
        for family in families.values():
            while family:
                candidate=family.pop(0)
                if any(max(abs(candidate['start_delays_s'][r]-other['start_delays_s'][r])for r in robots)
                       <minimum_seed_separation_s-1e-9 for other in selected):continue
                candidate.update(type='numeric_processing_overlap',proposal_method='interaction_priority_exchange',
                    selected_tasks=_processing_targets(execution,candidate['start_delays_s'],candidate['processing_windows_s']),
                    target_source='actual_selected_motion_events',local_processing_geometry_verified=False)
                selected.append(candidate);break
            if len(selected)>=maximum_seeds:break
    return selected


def _tail_wait_credit(execution,spans):
    """Existing solver holds after an arm's last processing interval."""
    credits={r:[]for r in spans};seen=set()
    for event in sorted(execution['common_clock']['original_events'],key=lambda e:(e['time_s'],e['sequence'])):
        r=event['robot_id']
        if (event['event_code']!='WAIT_START'or event.get('glue_on')is not False
                or not spans[r]or event['time_s']<spans[r][-1][1]
                or 'air_source_node_index'not in event):continue
        owner=event['air_owner_id'];index=str(event['air_source_node_index']);key=r,owner,index
        if key in seen:continue
        seen.add(key)
        seconds=execution.get('air_node_waits_s',{}).get(r,{}).get(owner,{}).get(index,0.)
        if seconds>0:credits[r].append(dict(air_owner_id=owner,air_source_node_index=index,
            wait_start_s=event['time_s'],available_s=seconds))
    return credits


def propose_slack_overlap_seeds(execution, *, minimum_overlap_s=1., quantum_s=.025,
                               maximum_seeds=12, minimum_seed_separation_s=1.,
                               preserve_active_region_pairs=False):
    """Delay noncritical chains to overlap all registered processing arms.

    Adds no processing pause and changes no route geometry, nozzle or task
    order. The total completion bound is the input clock's actual Cmax. Returned
    controls are candidates, with independent all-pair verification mandatory.
    """
    if (not isfinite(minimum_overlap_s)or minimum_overlap_s<=0 or
        not isfinite(quantum_s)or quantum_s<=0 or type(maximum_seeds)is not int or maximum_seeds<1 or
        not isfinite(minimum_seed_separation_s)or minimum_seed_separation_s<0):
        raise ValueError('Positive finite overlap/quantum and seed budget required')
    robots,spans,ends=_intervals(execution)
    if len(robots)<2 or any(not spans[r]for r in robots):return []
    bound=execution['common_clock']['Cmax_s']
    if not isfinite(bound)or bound<max(ends.values())-1e-8:raise ValueError('Invalid completion bound')
    credits=_tail_wait_credit(execution,spans)
    credit_s={r:sum(v['available_s']for v in rows)for r,rows in credits.items()}
    available_slack={r:bound-ends[r]+credit_s[r]for r in robots}
    def completion(extras):
        return max(ends[r]+max(0.,extras.get(r,0.)-credit_s[r])for r in robots)
    def controls(extras):
        delays={r:execution.get('start_delays_s',{}).get(r,0.)+extras.get(r,0.)for r in robots}
        waits=deepcopy(execution.get('air_node_waits_s',{}));withdrawals=[]
        for r,rows in credits.items():
            remaining=extras.get(r,0.)
            for row in rows:
                take=min(remaining,row['available_s'])
                if take<=0:break
                waits[r][row['air_owner_id']][row['air_source_node_index']]-=take
                withdrawals.append(dict(robot_id=r,**row,withdrawn_s=take));remaining-=take
        return dict(start_delays_s=delays,air_node_waits_s=waits,wait_credit_redistribution=withdrawals,
            exact_release_times=True)
    definitions=execution['native_request']['shared_profile']['robots']
    groups={}
    if preserve_active_region_pairs:
        for r in robots:
            region=definitions[r].get('rail_region')
            if region:groups.setdefault(region,[]).append(r)
    locked=[]
    for members in groups.values():
        if len(members)<2:continue
        joint=spans[members[0]]
        for r in members[1:]:joint=_intersect(joint,spans[r])
        if sum(b-a for a,b in joint)>0:locked.append(tuple(members))
    def compatible(extras):
        return all(len({round(extras[r]/quantum_s)for r in group if r in extras})<=1 for group in locked)
    candidates=[];seen=set()
    for robot in sorted(robots,key=lambda r:(ends[r],r)):
        slack=available_slack[robot]
        if slack<quantum_s-1e-9:continue
        others=None
        for r in robots:
            if r!=robot:others=spans[r]if others is None else _intersect(others,spans[r])
        for a,b in spans[robot]:
            for u,v in others:
                # Align start, middle or end, and retain both neighboring grid
                # values. The geometry verifier chooses among these seeds.
                for value in (u-a,(u+v-a-b)/2,v-b):
                    for ticks in (floor(value/quantum_s),ceil(value/quantum_s)):
                        extra=ticks*quantum_s
                        if extra<=0 or extra>slack+1e-9:continue
                        if not compatible({r:extra if r==robot else 0. for r in robots}):continue
                        key=robot,ticks
                        if key in seen:continue
                        seen.add(key)
                        overlap=_intersect([(x+extra,y+extra)for x,y in spans[robot]],others)
                        duration=sum(y-x for x,y in overlap)
                        if duration<minimum_overlap_s-1e-9:continue
                        candidates.append(dict(schema='glueplan_slack_overlap_seed/v1',
                            robot_id=robot,added_start_delay_s=extra,available_slack_s=slack,
                            **controls({robot:extra}),
                            predicted_Cmax_s=completion({robot:extra}),
                            predicted_all_robot_processing_s=duration,processing_windows_s=overlap,
                            robot_count=len(robots),source_clock_sha256=execution['common_clock'].get('clock_sha256'),
                            accepted=False,joint_verified=False,requires_new_all_pair_check=True))
    # A single shift is insufficient when no three-arm processing window
    # exists. Anchor the critical chain and align the other chains jointly
    # within their individual slack, retaining a small temporal beam.
    anchor=max(robots,key=lambda r:(ends[r],r))
    for anchor_window in spans[anchor]:
        if anchor_window[1]-anchor_window[0]<minimum_overlap_s:continue
        beam=[(anchor_window,{anchor:0.})]
        for robot in sorted((r for r in robots if r!=anchor),key=lambda r:(available_slack[r],r)):
            next_beam=[];local_seen=set();slack=available_slack[robot]
            for (u,v),extras in beam:
                for a,b in spans[robot]:
                    for value in (0.,u-a,(u+v-a-b)/2,v-b):
                        for ticks in (floor(value/quantum_s),ceil(value/quantum_s)):
                            extra=ticks*quantum_s
                            if extra<0 or extra>slack+1e-9:continue
                            left,right=max(u,a+extra),min(v,b+extra)
                            if right-left<minimum_overlap_s-1e-9:continue
                            added=dict(extras,**{robot:extra})
                            if not compatible(added):continue
                            key=(left,right,tuple(sorted(added.items())))
                            if key not in local_seen:
                                local_seen.add(key);next_beam.append(((left,right),added))
            next_beam.sort(key=lambda x:(-(x[0][1]-x[0][0]),sum(x[1].values()),tuple(sorted(x[1].items()))))
            # Keep alternatives with different sets of delayed robots; a
            # slightly wider window must not erase all zero-shift options.
            patterns={};beam=[]
            for item in next_beam:
                pattern=tuple(r for r,x in sorted(item[1].items())if x>0)
                if patterns.get(pattern,0)>=2:continue
                patterns[pattern]=patterns.get(pattern,0)+1;beam.append(item)
                if len(beam)>=16:break
            if not beam:break
        for _,extras in beam:
            if set(extras)!=set(robots)or not any(extras.values()):continue
            key=tuple((r,round(extras[r]/quantum_s))for r in robots)
            if key in seen:continue
            seen.add(key);joint=None
            for r in robots:
                shifted=[(a+extras[r],b+extras[r])for a,b in spans[r]]
                joint=shifted if joint is None else _intersect(joint,shifted)
            duration=sum(b-a for a,b in joint)
            if duration<minimum_overlap_s-1e-9:continue
            candidates.append(dict(schema='glueplan_slack_overlap_seed/v1',robot_id=anchor,
                anchor_robot_id=anchor,added_delays_s=extras,added_start_delay_s=sum(extras.values()),
                available_slack_s=available_slack,**controls(extras),
                predicted_Cmax_s=completion(extras),
                predicted_all_robot_processing_s=duration,processing_windows_s=joint,
                robot_count=len(robots),source_clock_sha256=execution['common_clock'].get('clock_sha256'),
                preserved_relative_groups=[list(g)for g in locked],
                accepted=False,joint_verified=False,requires_new_all_pair_check=True))
    candidates.sort(key=lambda v:(-v['predicted_all_robot_processing_s'],v['predicted_Cmax_s'],
                                   v['added_start_delay_s'],v['robot_id']))
    chosen=[]
    events=execution['common_clock']['original_events']
    for candidate in candidates:
        if any(max(abs(candidate['start_delays_s'][r]-old['start_delays_s'][r])for r in robots)
               <minimum_seed_separation_s-1e-9 for old in chosen):continue
        targets=_processing_targets(execution,candidate['start_delays_s'],candidate['processing_windows_s'])
        candidate.update(type='numeric_processing_overlap',selected_tasks=targets,
            target_source='actual_selected_motion_events',local_processing_geometry_verified=False)
        chosen.append(candidate)
        if len(chosen)>=maximum_seeds:break
    return chosen
