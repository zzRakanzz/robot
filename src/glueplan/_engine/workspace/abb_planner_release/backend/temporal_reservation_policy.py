"""Score actual commanded hold/advance alternatives before native pair queries."""
from collections import OrderedDict
from dataclasses import replace
from math import ceil
from time import perf_counter
import numpy as np
from compose_current_execution import compose_execution
from shared_route_common_time import _state,fingerprint
from temporal_reservation_ranker import TemporalReservationRanker,arm_descriptor,pair_reference


def simultaneous_process_group(candidates,*,robots,compatible):
    """Maximize common glue time for simultaneous starts in a finite mode set.

    Each id maps to (robot, task, process duration). The caller checks the
    full pair motion including the shorter arm's final hold. Passing a group
    leaves approach, retreat and the rest of the schedule to the planner.
    """
    from functools import lru_cache
    groups={r:[] for r in robots}
    if not groups:raise ValueError('At least one robot required')
    for mode,(robot,task,duration) in candidates.items():
        if not np.isfinite(duration) or duration<=0:raise ValueError('Invalid process time')
        groups[robot].append(mode)
    if any(not group for group in groups.values()):return None
    def length(k):return candidates[k][2]
    for group in groups.values():group.sort(key=length,reverse=True)
    order=sorted(groups,key=lambda r:length(groups[r][0]))
    pair_ok=lru_cache(None)(compatible)
    best=0.;solution=None
    def visit(chosen,tasks,limit):
        nonlocal best,solution
        if len(chosen)==len(order):
            best=limit
            solution=dict(modes=dict(zip(order,chosen)),overlap_s=limit)
            return
        for k in groups[order[len(chosen)]]:
            bound=min(limit,length(k))
            if bound<=best:break
            task=candidates[k][1]
            if task in tasks:continue
            if all(pair_ok(i,k) for i in chosen):
                visit(chosen+[k],tasks|{task},bound)
    visit([],set(),float('inf'))
    return solution


def schedule_launches(durations,*,step_s,deadline_s,screen,verify,risk=None,max_states=50000):
    """Find common arrivals for fixed paths with waiting at either endpoint.

    Pair queries receive (a, b, start_b - start_a) in seconds. They must
    cover both endpoint holds and use identical geometry for this call.
    A failed check returns a witness time relative to a's start, even if
    negative. A passed check returns None. Risk only orders equal horizons.
    """
    from heapq import heappush,heappop
    from itertools import combinations
    ids=tuple(sorted(durations))
    lengths=tuple(durations[k]for k in ids)
    if not ids or not all(np.isfinite(t)and t>0 for t in (*lengths,step_s,deadline_s)):
        raise ValueError('Positive durations, grid step and horizon required')
    pairs=list(combinations(range(len(ids)),2))
    queue=[];seen=set();blocked={};cleared=set();checked=set();forecasts={}
    def insert(ticks,conflict=None,shift=None):
        base=min(ticks)
        if base:ticks=tuple(t-base for t in ticks)
        if ticks in seen:return
        end=max(t*step_s+d for t,d in zip(ticks,lengths))
        if end<=deadline_s:
            score=0.
            if risk is not None and conflict is not None:
                key=conflict,shift
                if key not in forecasts:
                    i,j,_=conflict
                    forecasts[key]=float(risk(ids[i],ids[j],shift*step_s,blocked[conflict]))
                    if not np.isfinite(forecasts[key]):raise ValueError('Invalid risk score')
                score=forecasts[key]
            seen.add(ticks)
            heappush(queue,(end,score,sum(ticks),ticks))
    def report(status,**extra):
        return dict(status=status,states=visited,excluded_offsets=len(blocked),
                    screened=len(checked),verified=len(cleared),forecasts=len(forecasts),
                    accepted=False,**extra)
    insert((0,)*len(ids))
    visited=0
    while queue and visited<max_states:
        end,_,_,ticks=heappop(queue);visited+=1
        keys=[(i,j,ticks[j]-ticks[i])for i,j in pairs]
        failed=next((k for k in keys if k in blocked),None)
        for gate,passed in ((screen,checked),(verify,cleared)):
            if failed is not None:break
            for key in keys:
                if key in passed:continue
                i,j,delta=key
                witness=gate(ids[i],ids[j],delta*step_s)
                if witness is not None:
                    if not np.isfinite(witness):raise ValueError('Invalid conflict time')
                    blocked[key]=witness;failed=key;break
                passed.add(key)
        if failed is None:
            return report('pair_checks_passed',starts={r:t*step_s for r,t in zip(ids,ticks)},arrival_s=end)
        i,j,delta=failed
        # Every repair must delay at least one member of the conflicting pair.
        for robot in (i,j):
            candidate=list(ticks)
            direction=1 if robot==j else -1
            shift=delta+direction
            while (i,j,shift) in blocked:shift+=direction
            candidate[robot]+=abs(shift-delta)
            insert(tuple(candidate),failed,shift)
    return report('budget_pending' if queue else 'no_schedule_in_grid')


def reserve_approaches(source,paths,*,step_s,deadline_s,clearance_m,learned=True,max_states=50000):
    """Schedule prechecked gun-off approaches in a single static station.

    Each input path starts at rest, retains its physical tool and holds
    the last pose until all arms arrive. Relative offsets cover all holds.
    """
    from functools import lru_cache
    from bisect import bisect_right
    from pathlib import Path
    geom=source.geometry
    if set(paths)!=set(source.station.scenario.profile.robot_ids):
        raise ValueError('Include every robot, using a stationary path for idle arms')
    if not 0<clearance_m<=geom.cap_m:raise ValueError('Clearance outside distance query range')
    arms={};times={};poses={}
    for r,row in paths.items():
        arms[r]=arm=source.arm(r,row['tool_symbol'])
        times[r]=ts=np.asarray(row['time_s'],float)
        poses[r]=q=np.asarray(row['q7'],float)
        if (ts.ndim!=1 or len(ts)<2 or ts[0]!=0 or not np.isfinite(ts).all()
                or np.any(np.diff(ts)<=0) or q.shape!=(len(ts),7) or not np.isfinite(q).all()
                or np.any(q<arm.axis_bounds[:,0]) or np.any(q>arm.axis_bounds[:,1])
                or np.any(row.get('glue_on',False))):
            raise ValueError('Expected gun-off commands within registered travel')
    @lru_cache(2048)
    def at(r,t):
        ts=times[r];q=poses[r]
        if t<0:return at(r,0.)
        if t>ts[-1]:return at(r,ts[-1])
        j=bisect_right(ts,t)
        state=q[-1] if j==len(ts) else q[j-1]+(q[j]-q[j-1])*((t-ts[j-1])/(ts[j]-ts[j-1]))
        return geom.pose(arms[r],state)
    witnesses={};proof={};queries=0
    @lru_cache(8192)
    def distance(r,h,tr,th):
        nonlocal queries
        queries+=1
        return geom.pair_clearance(at(r,tr),at(h,th)).distance_m
    def gap(r,h,t,delta):
        return distance(r,h,min(times[r][-1],max(0.,t)),min(times[h][-1],max(0.,t-delta)))
    def screen(r,h,delta):
        prior=witnesses.setdefault((r,h),[])
        for t in prior:
            if gap(r,h,t,delta)<clearance_m:return t
        for t in np.arange(min(0.,delta),max(times[r][-1],times[h][-1]+delta)+.25,.25):
            if gap(r,h,t,delta)<clearance_m:
                prior.insert(0,t)
                return t
        return None
    def verify(r,h,delta):
        union=sorted(set(times[r])|set(times[h]+delta))
        low=float('inf');count=0
        for l,u in zip(union,union[1:]):
            n=max(1,ceil((u-l)/.025))
            for k,shift in ((r,0.),(h,delta)):
                ts=times[k];j=bisect_right(ts,(l+u)*.5-shift)
                if 0<j<len(ts):
                    d=abs(poses[k][j]-poses[k][j-1])*((u-l)/(ts[j]-ts[j-1]))
                    n=max(n,ceil(d[0]/.004),ceil(d[1:].max()/.01))
            local=float('inf')
            for level,size in enumerate((n,max(n,ceil((u-l)/.002)))):
                if level and (local>=max(.02,2*clearance_m) or size==n):break
                for t in np.linspace(l,u,size+1):
                    local=min(local,gap(r,h,t,delta));count+=1
                    if local<clearance_m:
                        witnesses[r,h].insert(0,t)
                        return t
            low=min(low,local)
        proof[r,h,round(delta/step_s)]=dict(robot_a=r,robot_b=h,offset_s=delta,checks=count,lower_bound_m=low)
        return None
    ranker=None
    args=dict(step_s=step_s,deadline_s=deadline_s,screen=screen,verify=verify,max_states=max_states)
    if learned:
        ranker=TemporalProposalRanker(Path(__file__).with_name('neural_temporal')/'temporal_ranker.npz',
                                      source.station.scenario.profile,source.arm)
        ranker.bind_registered_axes()
        result=ranker.schedule_approaches(paths,**args)
    else:
        result=schedule_launches({r:t[-1] for r,t in times.items()},**args)
    from itertools import combinations
    starts=result.get('starts',{})
    return dict(result,geometry_queries=queries,reused_samples=distance.cache_info().hits,clearance_m=clearance_m,
                model=ranker.summary()if ranker else None,
                pair_evidence=[proof[r,h,round((starts[h]-starts[r])/step_s)]for r,h in combinations(sorted(starts),2)])


def shifted_conflict_times(witness_s, added_wait_s, duration_s, horizon_s):
    """Forecast the renewed approach after one arm yields, including its resumed motion."""
    if added_wait_s<=0:return ()
    stop=min(duration_s,witness_s+added_wait_s)
    if stop<=witness_s:return ()
    count=min(8,max(1,int(np.ceil((stop-witness_s)/(2*horizon_s)))))
    return tuple(max(horizon_s,witness_s+(stop-witness_s)*i/count)for i in range(1,count+1))


def make_temporal_proposal_ranker(profile,geometry,*,station=None):
    from pathlib import Path
    ranker=TemporalProposalRanker(Path(__file__).with_name('neural_temporal')/'temporal_ranker.npz',
        profile,lambda robot,tool:geometry.load_arm(robot,tool))
    ranker.bind_registered_axes()
    if station is not None:
        if not hasattr(station,'_temporal_proposal_rankers'):station._temporal_proposal_rankers=[]
        station._temporal_proposal_rankers.append(ranker)
    return ranker


def summarize_temporal_rankers(rankers):
    """Count actual per-request instances once, including nested repairs."""
    summaries=[ranker.summary()for ranker in {id(r):r for r in rankers}.values()]
    return dict(configured=bool(summaries),ranker_instances=len(summaries),
        ranked_proposals=sum(s['ranked_proposals']for s in summaries),
        cached_proposals=sum(s['cached_proposals']for s in summaries),
        model_forward_calls=sum(s['commanded_pair_windows']for s in summaries),
        inference_wall_s=sum(s['ranking_wall_s']for s in summaries),
        model_sha256s=sorted({s['model_sha256']for s in summaries}),
        instances=summaries,physical_acceptance_claimed=False)


class TemporalProposalRanker:
    def __init__(self,checkpoint,profile,load_arm):
        self.model=TemporalReservationRanker(checkpoint);self.profile=profile;self.load_arm=load_arm
        self.arms={};self.descriptors=OrderedDict();self.scores={};self.proposals=0;self.windows=0
        self.pair_references={};self.cached_proposals=0;self.ranking_wall_s=0.;self.trace=[]

        self.reversed_e1=set()
        self.initial_tools={}
        self.disabled_reason=None

    def bind_registered_axes(self):
        """The station factory calls this once. Compare the registration with FK."""
        from feedback_ranker import registered_e1
        if not callable(getattr(self.profile,'to_dict',None)):
            self.disabled_reason='Station profile has no axis registration'
            return
        profile=self.profile.to_dict()
        for robot in self.profile.robot_ids:
            reverse,reason=registered_e1(profile,robot)
            if reason:
                self.disabled_reason=reason
                return
            record=profile['robots'][robot]
            tool=record['source_initial_tool_symbol']
            self.initial_tools[robot]=tool
            arm=self.load_arm(robot,tool)
            if getattr(arm,'rail_sign',None)!=record['e1_world_displacement_per_m'][0]:
                self.disabled_reason=f'{robot}: FK and station E1 registrations differ'
                return
            self.arms[robot,tool]=replace(arm,rail_bounds=self.profile.rail_interval(robot))
            if reverse:self.reversed_e1.add(robot)

    def describe(self,robot,state):
        key=(robot,state['tool_symbol'],tuple(state['q7']))
        if key in self.descriptors:
            self.descriptors.move_to_end(key);return self.descriptors[key]
        arm_key=key[:2]
        if arm_key not in self.arms:self.arms[arm_key]=replace(self.load_arm(*arm_key),rail_bounds=self.profile.rail_interval(robot))
        # Run FK on native commands, then change only the network descriptor.
        value=arm_descriptor(self.arms[arm_key],state)
        if robot in self.reversed_e1:
            for field in ('q','bounds','axis_directions'):
                value[field]=value[field].copy()
            value['q'][0]*=-1
            value['axis_directions'][0]*=-1
            value['bounds'][0]=-value['bounds'][0,::-1]
        self.descriptors[key]=value
        if len(self.descriptors)>8192:self.descriptors.popitem(last=False)
        return value

    def score_commands(self,history):
        # Reference centers must come from the station even for cropped windows.
        a,b=history[0]['robot_a'],history[0]['robot_b']
        return self.model.predict(history,self.describe,**self._normalizer(a,b))

    def _normalizer(self,a,b):
        key=tuple(sorted((a,b)))
        if key not in self.pair_references:
            pd=self.profile.to_dict()
            rotation=np.asarray(pd['world_from_workpiece_m'],float)[:3,:3]
            points=[self.describe(r,dict(q7=list(self.profile.initial_q7(r)),
                    tool_symbol=pd['robots'][r]['source_initial_tool_symbol']))['axis_points_m'][0]
                    for r in key]
            self.pair_references[key]=pair_reference(points[0],points[1],rotation)
        return self.pair_references[key]

    def schedule_approaches(self,paths,*,step_s,deadline_s,screen,verify,max_states=50000):
        """Choose launch offsets from current gun-off commands and pair feedback."""
        if self.disabled_reason:raise ValueError(self.disabled_reason)
        samples={}
        for robot,row in paths.items():
            times=np.asarray(row['time_s'],float)
            q=np.asarray(row['q7'],float)
            if (times.ndim!=1 or len(times)<2 or times[0]!=0 or not np.isfinite(times).all()
                    or np.any(np.diff(times)<=0) or q.shape!=(len(times),7) or not np.isfinite(q).all()):
                raise ValueError('Expected a strictly increasing seven-axis approach from t=0')
            samples[robot]=times,q,row['tool_symbol']
        def state(robot,t):
            times,q,tool=samples[robot]
            idx=times.searchsorted(t,side='right')
            if idx==0:x=q[0]
            elif idx==len(times):x=q[-1]
            else:
                alpha=(t-times[idx-1])/(times[idx]-times[idx-1])
                x=q[idx-1]+alpha*(q[idx]-q[idx-1])
            return dict(q7=x,glue_on=False,tool_symbol=tool,phase='approach'if 0<t<times[-1]else'hold')
        def predict(a,b,delta,witness):
            started=perf_counter()
            at=witness-self.model.forecast_horizon_s
            history=[dict(time_s=j*.1,robot_a=a,robot_b=b,state_a=state(a,t),state_b=state(b,t-delta))
                     for j,t in enumerate(at-np.arange(7,-1,-1)*.1)]
            score=self.score_commands(history)['collision_risk_score']
            self.windows+=1
            self.ranking_wall_s+=perf_counter()-started
            return score
        result=schedule_launches({r:v[0][-1]for r,v in samples.items()},step_s=step_s,
            deadline_s=deadline_s,screen=screen,verify=verify,risk=predict,max_states=max_states)
        self.proposals+=result['states']
        return dict(result,model_sha256=self.model.model_sha256)

    def _forecast_pair(self,chains,times,a,b,target_time_s):
        at=target_time_s-self.model.forecast_horizon_s
        history=[dict(time_s=max(0.,t),robot_a=a,robot_b=b,
            state_a=_state(chains[a],max(0.,t),times[a]),state_b=_state(chains[b],max(0.,t),times[b]))
            for t in(at-.1*i for i in reversed(range(8)))if t>=-1e-9]
        return self.score_commands(history)['collision_risk_score']

    def order_release_hints(self,components,hints,air_node_waits_s,*,completion_bound_s):
        """Use the trained temporal network before the first full-clock trial.

        Release/processing controls are generated from actual assigned paths.
        All hints survive ordering; only the native all-pair gate admits them.
        """
        if not np.isfinite(completion_bound_s)or completion_bound_s<=0:raise ValueError('Positive finite completion bound required')
        if self.disabled_reason:return list(hints)
        from current_verified_playback import component_command_fingerprint
        command=component_command_fingerprint(components);ordered=[]
        for index,hint in enumerate(hints):
            source=hint['source']
            waits=hint.get('air_node_waits_s',air_node_waits_s)
            groups=dict(selected_tasks=source['selected_tasks'])
            if source.get('protected_tasks'):
                groups['protected_tasks']=source['protected_tasks']
            signature=fingerprint(dict(kind='retimed_release_hint',command=command,
                parent=source['source_clock_sha256'],delays=hint['start_delays_s'],waits=waits,
                completion_bound_s=completion_bound_s,**groups))
            result=self.scores.get(signature)
            if result is not None:self.cached_proposals+=1
            else:
                began=perf_counter()
                raw=compose_execution(components,[],self.profile,start_delays_s=hint['start_delays_s'],
                    air_node_waits_s=waits,events_only=True)
                chains={r:c['original_clock_nodes']for r,c in raw['command_chains'].items()}
                times={r:[e['time_s']for e in nodes]for r,nodes in chains.items()};targets={}
                # One long process may serve both windows. Resolve its actual
                # approach and dispensing boundaries just once on this clock.
                modes={(r,t['task_id'],t['mode_id']) for group in groups.values() for r,t in group.items()}
                for robot,task_id,mode_id in modes:
                    events=[e for e in chains[robot]if e.get('seam_id')==task_id]
                    start=next(e['time_s']for e in events if e['event_code']=='DISPENSE_START'and e['owner_id']==mode_id)
                    end=next(e['time_s']for e in events if e['event_code']=='DISPENSE_END'and e['owner_id']==mode_id)
                    approach=next(e['time_s']for e in events if e['event_code']=='AIR_MOVE_START')
                    targets.setdefault(robot,set()).update((approach,(approach+start)/2,start,end))
                # A prefix shift can leave the two longest dispense windows
                # untouched. Score the actual changed reservation as well.
                hold_targets={}
                for robot in waits:
                    opened={}
                    for event in chains[robot]:
                        owner=event.get('owner_id','')
                        if not owner.startswith('air_wait:'):continue
                        if event['event_code']=='WAIT_START':
                            opened[owner]=event['time_s']
                        elif event['event_code']=='WAIT_END':
                            left=opened.pop(owner);right=event['time_s']
                            hold_targets.setdefault(robot,set()).update((left,(left+right)/2,right))
                    if opened:raise ValueError('Unclosed reservation on the candidate clock')
                checks=[];robots=sorted(chains)
                for i,a in enumerate(robots):
                    for b in robots[i+1:]:
                        wait_times={max(self.model.forecast_horizon_s,t) for t in
                            hold_targets.get(a,set())|hold_targets.get(b,set())}
                        centers=sorted({max(self.model.forecast_horizon_s,t)
                            for t in targets.get(a,set())|targets.get(b,set())if t<=raw['Cmax_s']}|wait_times)
                        for at in centers:
                            checks.append(dict(robot_a=a,robot_b=b,time_s=at,
                                air_wait_sample=at in wait_times,
                                collision_risk_score=self._forecast_pair(chains,times,a,b,at)))
                if not checks:raise ValueError('Release policy needs actual selected processing intervals')
                risk=max(c['collision_risk_score']for c in checks);elapsed=perf_counter()-began
                local=[c['collision_risk_score'] for c in checks if c['air_wait_sample']]
                result=dict(kind='retimed_release_hint',collision_risk_score=risk,
                    air_wait_sample_count=len(local),air_wait_mean_score=float(np.mean(local)) if local else None,
                    mean_risk_score=float(np.mean([c['collision_risk_score']for c in checks])),
                    predicted_Cmax_s=raw['Cmax_s'],expected_search_priority=raw['Cmax_s']/completion_bound_s+risk,
                    model_sha256=self.model.model_sha256,parent_clock_sha256=source['source_clock_sha256'],
                    proposal_sha256=signature,sampled_pair_windows=len(checks),history_steps=8,history_step_s=.1,
                    forecast_horizon_s=self.model.forecast_horizon_s,ranking_wall_s=elapsed,
                    forecast_pair_checks=sorted(checks,key=lambda c:-c['collision_risk_score']),
                    all_candidates_retained=True,physical_acceptance_claimed=False)
                self.proposals+=1;self.windows+=len(checks);self.ranking_wall_s+=elapsed;self.scores[signature]=result
                if len(self.trace)<16:self.trace.append(dict(result))
            source['temporal_neural_ranking']=result
            ordered.append((result['expected_search_priority'],result['predicted_Cmax_s'],result['mean_risk_score'],index,hint))
        return [row[-1]for row in sorted(ordered,key=lambda row:row[:-1])]

    def __call__(self,components,parent,proposal):
        if self.disabled_reason:return None
        source=proposal['repair_source'];robot=source['yielding_robot'];peer=source['reserved_robot']
        signature=fingerprint(dict(parent=parent['clock_sha256'],yielding_robot=robot,reserved_robot=peer,
            relocation=([source[k] for k in ('wait_owner','wait_node','original_wait_owner','original_wait_node')]
                        if source.get('variant')=='relocate_existing_hold' else None),
            added_wait_s=source.get('added_wait_s',0.),
            witness_time_s=source['actual_counterexample']['time_s'],
            start_delays_s=proposal['start_delays_s'],air_node_waits_s=proposal['air_node_waits_s']))
        if signature in self.scores:
            self.cached_proposals+=1
            proposal['repair_source']['temporal_neural_ranking']=self.scores[signature]
            return self.scores[signature]
        if robot==peer or robot not in self.profile.robot_ids or peer not in self.profile.robot_ids:
            raise ValueError('Temporal action refers to an invalid current robot pair')
        started=perf_counter()
        raw=compose_execution(components,[],self.profile,start_delays_s=proposal['start_delays_s'],air_node_waits_s=proposal['air_node_waits_s'],wait_events_only=True)
        events=raw['original_events'];chains={r:v['original_clock_nodes']for r,v in raw['command_chains'].items()}
        times={r:[e['time_s']for e in v]for r,v in chains.items()}
        witness=source['actual_counterexample'];center=witness['time_s']
        own=[];starts={};wait_intervals=[]
        for event in sorted(events,key=lambda e:(e['time_s'],e['sequence'])):
            if not event['owner_id'].startswith('air_wait:'):continue
            key=event['robot_id'],event['owner_id']
            if event['event_code']=='WAIT_START':starts[key]=event['time_s']
            elif event['event_code']=='WAIT_END':
                span=(starts[key],event['time_s']);wait_intervals.append((key,span))
                if key[0]==robot:own.append(span)
        # Evaluate the changed local occupancy and the original witnessed crossing.
        active=[(a,b)for a,b in own if a<=center+1e-8<=b or abs(a-center)<10.]
        if active:
            begin,end=min(active,key=lambda span:min(abs(center-span[0]),abs(center-span[1])))
            centers=sorted({center,*np.linspace(begin,end,7).tolist(),end+.1})
        else:centers=[max(0.,center-.25),center,center+.25,center+1.]
        # At startup no pre-zero command history exists. Use the earliest
        # supported forecast target and let encode_history mask missing steps.
        centers=sorted({max(self.model.forecast_horizon_s,t)for t in centers
            if t<=raw['Cmax_s']+1e-9})
        # Keeping a joint processing window can add a long wait to an arm that
        # was not one of the original conflicting pair. Score those changed
        # occupancies on their own actual time spans, rather than only near
        # the yielding arm's original conflict.
        changed={}
        for rid,owners in proposal['air_node_waits_s'].items():
            previous=parent.get('air_node_waits_s',{}).get(rid,{})
            for owner,nodes in owners.items():
                for node,duration in nodes.items():
                    old=previous.get(owner,{}).get(str(node),0.)
                    if duration>0 and abs(duration-old)>1e-9:
                        changed[rid,f'air_wait:{owner}:{node}']=dict(previous_wait_s=old,proposed_wait_s=duration)
        forecast_requests={tuple(sorted((robot,other))):set(centers)
            for other in self.profile.robot_ids if other!=robot}
        resumed=shifted_conflict_times(center,source.get('added_wait_s',0.),raw['Cmax_s'],
                                       self.model.forecast_horizon_s)
        forecast_requests[tuple(sorted((robot,peer)))].update(resumed)
        relocation=None
        if source.get('variant')=='relocate_existing_hold':
            # Moving a hold upstream shifts the intervening path. Its old
            # node no longer emits WAIT_END on the candidate clock.
            new_owner=f"air_wait:{source['wait_owner']}:{source['wait_node']}"
            release=next(end for (r,owner),(_,end) in wait_intervals if r==robot and owner==new_owner)
            arrival=next(e['time_s'] for e in chains[robot] if e['event_code']=='PATH_SAMPLE'
                and e['owner_id']==source['original_wait_owner']
                and e['air_source_node_index']==source['original_wait_node'])
            if arrival<release-1e-8:raise ValueError('Relocated hold must precede its original node')
            # Include a midpoint even on a short motion. At the old node the
            # original and proposed clocks coincide again.
            steps=min(8,max(2,ceil((arrival-release)/(2*self.model.forecast_horizon_s))))
            local={max(self.model.forecast_horizon_s,t) for t in np.linspace(release,arrival,steps+1).tolist()}
            for other in self.profile.robot_ids:
                if other!=robot:forecast_requests[tuple(sorted((robot,other)))].update(local)
            relocation=dict(release_s=release,rejoin_s=arrival,forecast_times_s=sorted(local))
        affected=[]
        for key,(begin,end)in wait_intervals:
            if key not in changed:continue
            rid,owner=key
            local={max(self.model.forecast_horizon_s,t)for t in [*np.linspace(begin,end,7).tolist(),end+.1]
                if t<=raw['Cmax_s']+1e-9}
            for other in self.profile.robot_ids:
                if other!=rid:forecast_requests.setdefault(tuple(sorted((rid,other))),set()).update(local)
            affected.append(dict(robot_id=rid,owner_id=owner,begin_s=begin,end_s=end,**changed[key]))
        values=[];forecast_checks=[]
        for (a,b),targets in sorted(forecast_requests.items()):
            for at in sorted(targets):
                risk=self._forecast_pair(chains,times,a,b,at);values.append(risk)
                forecast_checks.append(dict(robot_a=a,robot_b=b,
                    time_s=at,collision_risk_score=risk))
        self.proposals+=1;self.windows+=len(values)
        elapsed=perf_counter()-started;self.ranking_wall_s+=elapsed
        result=dict(collision_risk_score=max(values),mean_risk_score=float(np.mean(values)),model_sha256=self.model.model_sha256,
            sampled_pair_windows=len(values),physical_acceptance_claimed=False,
            yielding_robot=robot,reserved_robot=peer,witness_time_s=center,
            parent_clock_sha256=parent['clock_sha256'],proposal_sha256=signature,
            forecast_target_times_s=sorted({t for targets in forecast_requests.values()for t in targets}),
            changed_wait_intervals=affected,
            relocated_motion=relocation,
            resumed_pair_target_times_s=list(resumed),
            forecast_pair_checks=sorted(forecast_checks,key=lambda row:(-row['collision_risk_score'],row['time_s'],row['robot_a'],row['robot_b'])),
            history_step_s=.1,history_steps=8,
            forecast_horizon_s=self.model.forecast_horizon_s,ranking_wall_s=elapsed)
        if len(self.trace)<16:self.trace.append(dict(result))
        source['temporal_neural_ranking']=result;self.scores[signature]=result
        return result

    def summary(self):
        return dict(method='kinematic_cross_attention_and_causal_reservation_attention',
            normalization='fixed_initial_pair',referenced_pairs=len(self.pair_references),
            model_sha256=self.model.model_sha256,dataset_sha256=self.model.dataset_sha256,
            ranked_proposals=self.proposals,cached_proposals=self.cached_proposals,
            commanded_pair_windows=self.windows,ranking_wall_s=self.ranking_wall_s,
            first_proposal_trace=self.trace,geometry_acceptance_changed=False,
            disabled_reason=self.disabled_reason,reversed_e1_robots=sorted(self.reversed_e1))
