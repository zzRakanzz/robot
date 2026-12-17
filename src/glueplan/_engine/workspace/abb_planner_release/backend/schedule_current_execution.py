"""Coordinate fixed process paths using actual gun-off waiting locations."""
from collections import OrderedDict
from bisect import bisect_left
from copy import deepcopy
from heapq import heappop, heappush
from itertools import combinations
from math import ceil
from time import perf_counter

import numpy as np

from compose_current_execution import compose_execution
from shared_route_common_time import expected_pair_checks


def critical_release(trials,incumbent,base,quantum=.025):
    """Interpolate witnessed and successful relative releases on the current longest chain."""
    d=incumbent['start_delays_s']
    if not d or set(base)!=set(d) or any(incumbent.get('air_node_waits_s',{}).values()):return
    end={r:d[r]+t for r,t in base.items()}
    active=max(end,key=end.get)
    latest=round(d[active]/quantum)
    if abs(latest*quantum-d[active])>1e-8 or latest<2:return
    refs=[]
    for record in trials:
        pair=record['pair_result']
        if pair.get('status')!='conflict' or any(record.get('air_node_waits_s',{}).values()):continue
        w=pair.get('witness')or{}
        if 'robot_a'not in w or 'robot_b'not in w:continue
        a,b=w['robot_a'],w['robot_b']
        if active not in (a,b):continue
        other=b if active==a else a
        t=record['start_delays_s']
        projection=(d[other]+t[active]-t[other])/quantum
        if 0<=projection<=latest-2:refs.append((round(projection),other,record['candidate_index']))
    if not refs:return
    first,peer,parent=max(refs)
    mid=(latest+first+1)//2
    proposed={**d,active:round(mid*quantum,9)}
    if any(x['start_delays_s']==proposed and not any(x.get('air_node_waits_s',{}).values())for x in trials):return
    return dict(robot=active,peer=peer,conflict_source=parent,low_s=first*quantum,high_s=d[active],delays=proposed)


def align_release_slack(execution,base,quantum=.025):
    """Translate one chain within slack; rank overlap at all interval breakpoints."""
    from math import floor
    from collections import defaultdict
    clock=execution['common_clock']
    if any(execution.get('air_node_waits_s',{}).values()):return []
    delays=execution['start_delays_s']
    if set(delays)!=set(base):return []
    windows=defaultdict(list);starts={}
    for e in clock['original_events']:
        r=e['robot_id']
        if e['event_code']=='DISPENSE_START':starts[r]=e['time_s']
        elif e['event_code']=='DISPENSE_END':windows[r].append((starts.pop(r),e['time_s']))
    if len(windows)<2:return []
    ranked=[]
    for arm,own in windows.items():
        old=delays[arm]
        if abs(round(old/quantum)*quantum-old)>1e-8:continue
        lo=0;hi=floor((clock['Cmax_s']-old-base[arm]+1e-9)/quantum)
        if hi<0 or (lo==0 and hi==0):continue
        other=defaultdict(int)
        for r,intervals in windows.items():
            if r!=arm:
                for b,e in intervals:other[b]+=1;other[e]-=1
        points=defaultdict(lambda:[0,0]);count=0
        for t in sorted(other):
            new=count+other[t]
            # Only the windows with all other guns on or exactly one other gun
            # on can change the full-team or at-least-two duration, respectively.
            delta=[int(new==k)-int(count==k) for k in (len(windows)-1,1)]
            if any(delta):
                for b,e in own:
                    for j,dv in enumerate(delta):
                        points[t-e][j]+=dv;points[t-b][j]-=dv
            count=new
        probes={lo,0,hi}
        for p in points:
            k=floor(p/quantum)
            for v in (k,k+1):
                if lo<=v<=hi:probes.add(v)
        ticks={v*quantum:v for v in probes}
        slopes=[0,0];area=[0.,0.];result={}
        last=min(min(points),lo*quantum)
        for pos in sorted(set(points)|set(ticks)):
            for j in range(2):
                area[j]+=slopes[j]*(pos-last)
                slopes[j]+=points[pos][j]
            if pos in ticks:result[ticks[pos]]=tuple(area)
            last=pos
        for k,(all_s,two_s) in result.items():
            gain=round(all_s-result[0][0],8),round(two_s-result[0][1],8)
            if gain>(0.,0.):
                ranked.append((gain,-abs(k),arm,k))
    proposals=[];chosen=set()
    for gain,_,arm,k in sorted(ranked,reverse=True):
        if arm in chosen:continue
        chosen.add(arm)
        proposals.append(dict(robot=arm,gain_all_s=gain[0],gain_two_s=gain[1],
            delays={**delays,arm:round(delays[arm]+quantum*k,9)}))
    return proposals


class PairQueryBudgetPending(RuntimeError):
    """The caller stopped before issuing a new pair query; no collision verdict."""
    pass


class CurrentPairGeometry:
    """Original CAD queries plus nonrecursive rigid-motion lower bounds."""
    CERTIFICATE_SOURCE = 'rigid_motion_hausdorff_lower_bound'

    def __init__(self, source, profile, threshold_m=.007, *, on_certificate_record=None):
        from dataclasses import replace
        from shared_route_common_time import fingerprint
        if on_certificate_record is not None and not callable(on_certificate_record):
            raise TypeError('on_certificate_record must be callable or None')
        self.geometry = source.geometry
        self.module = source.geometry_module
        self.load_arm = source.base._load_arm
        self.profile = profile
        self.replace = replace
        self.threshold = threshold_m
        self.arms = {}
        self.poses = OrderedDict()
        self._pose_boxes = {}
        self.results = OrderedDict()
        self.queries = self.reused = self.refined = 0
        self.derived_certificates = self.ignored_derived_history = 0
        self.recorded_native_anchors = self.certificate_context_records = 0
        self._fingerprint = fingerprint
        self._certificate_recorder = on_certificate_record
        self._native_anchors = {}
        self._part_bounds = {}
        # The method is selected explicitly together with a durable record sink.
        # With no sink this instance is the unchanged native-query baseline.
        if on_certificate_record is None:return
        self._pose_snapshots = {}
        self._float_eps = float(np.finfo(np.float64).eps)
        self._proof_guard = float(self.module.NUMERICAL_GUARD_M)
        for part in self.geometry.parts:
            lo,hi=np.asarray(part.lo,float),np.asarray(part.hi,float)
            center=(lo+hi)*.5
            radius=float(np.linalg.norm((hi-lo)*.5))
            radius_guard=16*self._float_eps*(1+float(np.linalg.norm(lo))+float(np.linalg.norm(hi)))
            self._part_bounds[part.name]=dict(part=part,center=center,
                radius=float(np.nextafter(radius+radius_guard,np.inf)))
        self._certificate_context=dict(schema='rigid_part_hausdorff_context/v1',
            profile_id=profile.profile_id,instance_started_monotonic_s=perf_counter(),
            robot_geometry_metadata=deepcopy(self.geometry.metadata),
            threshold_m=self.threshold,native_numerical_guard_m=self._proof_guard,
            extra_distance_guard_m=self._proof_guard,float_roundoff_factor=128,
            rotation_norm='Frobenius_upper_bound_on_operator_norm',
            part_bounds=[dict(name=name,local_center_m=row['center'].tolist(),radius_upper_m=row['radius'])
                for name,row in self._part_bounds.items()],
            scope='sampled_same_instance_CAD_and_tools; no between-sample or body/self claim')
        self._context_id=fingerprint(self._certificate_context)
        self._context_emitted=False

    def retain_observation(self,row):
        a,b=row['state_a'],row['state_b']
        key=(row['robot_a'],a['tool_symbol'],tuple(a['q7']),
             row['robot_b'],b['tool_symbol'],tuple(b['q7']))
        answer=dict(row['answer'])
        # A resumed certificate must not acquire a new native origin. The
        # original exact native cache remains supported; neither seeds anchors.
        if answer.get('source')==self.CERTIFICATE_SOURCE:
            self.ignored_derived_history+=1
            return
        answer.pop('reused_identical_geometry',None)
        self.results[key]=answer

    def pose(self, robot, state):
        key = robot, state['tool_symbol'], tuple(state['q7'])
        if key in self.poses:
            self.poses.move_to_end(key)
            return self.poses[key]
        arm_key = key[:2]
        if arm_key not in self.arms:
            arm = self.load_arm(*arm_key)
            self.arms[arm_key] = self.replace(arm, rail_bounds=self.profile.rail_interval(robot))
        pose = self.geometry.pose(self.arms[arm_key],state['q7'])
        self.poses[key] = pose
        self._pose_boxes[key]=(np.array([p.lo for p in pose.parts]),
                               np.array([p.hi for p in pose.parts]))
        if self._certificate_recorder is not None:
            # Numeric data only: no additional placed-part or native-model
            # references. Its lifetime is exactly the existing pose LRU.
            self._pose_snapshots[key] = self._snapshot(pose)
        if len(self.poses)>512:
            expired,_=self.poses.popitem(last=False)
            self._pose_boxes.pop(expired,None)
            if self._certificate_recorder is not None:
                self._pose_snapshots.pop(expired,None)
        return pose

    def _pair_queue(self,a,b,boxes_a,boxes_b):
        left,right=boxes_a
        low,high=boxes_b
        limit=np.nextafter(self.geometry.cap_m+self.module.NUMERICAL_GUARD_M,np.inf)
        separated=np.any((left[:,None,:]-high>limit)|(low-right[:,None,:]>limit),axis=2)
        i,j=np.nonzero(~separated)
        return [(self.module._lower_gap(a.parts[x],b.parts[y]),a.parts[x],b.parts[y])
                for x,y in zip(i,j)]

    def _snapshot(self,pose):
        names=[];matrices=[];centers=[];radii=[]
        if len(pose.parts)!=len(self._part_bounds):return None
        for placed in pose.parts:
            row=self._part_bounds.get(placed.name)
            if row is None or placed.part is not row['part'] or placed.transform is None:return None
            matrix=np.asarray(placed.transform,float)
            if matrix.shape!=(4,4)or not np.isfinite(matrix).all():return None
            names.append(placed.name);matrices.append(matrix)
            centers.append(row['center']);radii.append(row['radius'])
        if len(set(names))!=len(self._part_bounds):return None
        matrices=np.asarray(matrices,float)
        rotations=matrices[:,:3,:3].copy()
        world_centers=(rotations@np.asarray(centers,float)[...,None])[...,0]+matrices[:,:3,3]
        if not np.isfinite(world_centers).all():return None
        return (tuple(names),world_centers,rotations,np.asarray(radii,float),
            np.linalg.norm(world_centers,axis=1),np.linalg.norm(rotations,ord='fro',axis=(1,2)))

    def _displacement_bound(self,previous,current):
        if previous is None or current is None or previous[0]!=current[0]:return None
        names,c0,R0,radii,norm_c0,norm_R0=previous
        _,c1,R1,_,norm_c1,norm_R1=current
        # Each P entry uses the unchanged scalar formula and outward rounding.
        center=np.nextafter(np.linalg.norm(c1-c0,axis=1),np.inf)
        rotation=np.nextafter(np.linalg.norm(R1-R0,ord='fro',axis=(1,2)),np.inf)
        moved=np.nextafter(center+radii*rotation,np.inf)
        scale=1+norm_c0+norm_c1+radii*(1+norm_R0+norm_R1)
        protect=np.nextafter(128*self._float_eps*scale,np.inf)
        if not np.isfinite(moved).all()or not np.isfinite(protect).all():return None
        limiting=int(np.argmax(moved))
        return float(moved[limiting]),float(np.max(protect)),names[limiting]

    @staticmethod
    def _serialized_snapshot(snapshot):
        names,centers,rotations,_,_,_=snapshot
        return [dict(part=name,world_center_m=center.tolist(),rotation=rotation.tolist())
            for name,center,rotation in zip(names,centers,rotations)]

    def _certificate_records(self,anchor):
        if not self._context_emitted:
            self._certificate_recorder(dict(record_kind='certificate_context_record',
                **self._certificate_context,context_id=self._context_id))
            self._context_emitted=True
            self.certificate_context_records+=1
        if not anchor['emitted']:
            self._certificate_recorder(dict(record_kind='native_anchor_record',schema='native_pair_anchor_snapshot/v1',
                context_id=self._context_id,native_anchor_id=anchor['id'],native_query_sequence=anchor['sequence'],
                native_query_key=anchor['key'],native_answer=anchor['answer'],
                local_bounds_reference='part_bounds in certificate_context_record',
                parts_a=self._serialized_snapshot(anchor['snapshots'][0]),
                parts_b=self._serialized_snapshot(anchor['snapshots'][1])))
            anchor['emitted']=True
            self.recorded_native_anchors+=1

    def _store_result(self,key,result):
        self.results[key]=result
        if len(self.results)>1000000:self.results.popitem(last=False)

    def __call__(self, robot_a, state_a, robot_b, state_b):
        key = (robot_a,state_a['tool_symbol'],tuple(state_a['q7']),
               robot_b,state_b['tool_symbol'],tuple(state_b['q7']))
        if key in self.results:
            self.reused += 1
            self.results.move_to_end(key)
            return dict(self.results[key],reused_identical_geometry=True)
        a,b = self.pose(robot_a,state_a),self.pose(robot_b,state_b)
        pair_key=robot_a,state_a['tool_symbol'],robot_b,state_b['tool_symbol']
        snapshots=(self._pose_snapshots[key[:3]],self._pose_snapshots[key[3:]])if self._certificate_recorder is not None else (None,None)
        anchor=self._native_anchors.get(pair_key)
        if anchor is not None:
            first=self._displacement_bound(anchor['snapshots'][0],snapshots[0])
            second=self._displacement_bound(anchor['snapshots'][1],snapshots[1])
            if first is not None and second is not None:
                margin=float(np.nextafter(self._proof_guard+first[1]+second[1],np.inf))
                lower_bound=float(np.nextafter(anchor['answer']['lower_bound_m']-first[0]-second[0]-margin,-np.inf))
                if np.isfinite(lower_bound)and lower_bound>=self.threshold:
                    result=dict(status='clear',lower_bound_m=lower_bound,upper_bound_m=None,
                        limiting_parts=None,contact=False,capped=True,surface_refined=False,
                        source=self.CERTIFICATE_SOURCE,query_count=0,threshold_m=self.threshold,
                        certificate=dict(schema='rigid_motion_pair_lower_bound/v1',context_id=self._context_id,
                            native_anchor_id=anchor['id'],native_query_key_fingerprint=self._fingerprint(anchor['key']),
                            current_query_key_fingerprint=self._fingerprint(key),
                            native_lower_bound_m=anchor['answer']['lower_bound_m'],
                            displacement_bound_a_m=first[0],displacement_bound_b_m=second[0],
                            max_displacement_part_a=first[2],max_displacement_part_b=second[2],
                            extra_numerical_guard_m=margin,nonrecursive_native_anchor=True))
                    # Persist the native origin before accepting its first
                    # derived result, including calls outside check_pairs.
                    self._certificate_records(anchor)
                    self.derived_certificates+=1
                    self._store_result(key,result)
                    return dict(result,reused_identical_geometry=False)
        # _query stops once the box gap exceeds the initial cap plus its
        # guard. Reject only pairs separated on an axis beyond that bound.
        # Keep original row-major order for tied distances and use the exact
        # scalar gaps on every remaining pair, including surface refinement.
        queued=self._pair_queue(a,b,self._pose_boxes[key[:3]],self._pose_boxes[key[3:]])
        lower = self.geometry._query(queued)
        refined = False
        if lower.distance_m<self.threshold:
            lower = self.geometry._query(queued,refine_self=True)
            self.refined += 1
            refined = True
        upper = (0. if lower.intersecting else
                 lower.distance_m+self.module.NUMERICAL_GUARD_M if refined and not lower.capped else None)
        status = ('clear' if lower.distance_m>=self.threshold else
                  'conflict' if lower.intersecting or upper is not None and upper<self.threshold else
                  'distance_unresolved')
        result = dict(status=status,lower_bound_m=lower.distance_m,upper_bound_m=upper,
            limiting_parts=lower.pair,contact=lower.intersecting,capped=lower.capped,
            surface_refined=refined,source='original_link_nozzle_geometry',
            query_count=lower.query_count,threshold_m=self.threshold)
        self.queries += 1
        if snapshots[0]is not None and snapshots[1]is not None:
            anchor_id=self._fingerprint(dict(context_id=self._context_id,native_query_sequence=self.queries,
                query_key=key,answer=result))
            result['native_anchor_id']=anchor_id
            self._native_anchors[pair_key]=dict(id=anchor_id,sequence=self.queries,key=key,
                answer=dict(result),snapshots=snapshots,emitted=False)
        else:
            self._native_anchors.pop(pair_key,None)
        self._store_result(key,result)
        return dict(result,reused_identical_geometry=False)


def check_pairs(clock, oracle, *, screen_period_s=None, on_record=None):
    """Screen rejects quickly; acceptance uses all execution-robot pairs at every node."""
    rows = clock['rows']
    if not rows:raise ValueError('Pair checking requires a nonempty explicit clock')
    robot_ids=tuple(sorted(rows[0]['robots']))
    if not robot_ids or any(set(row['robots'])!=set(robot_ids)for row in rows):
        raise ValueError('A scoped pair check must retain the same explicit robots at every sample')
    selected = range(len(rows))
    if screen_period_s is not None:
        selected,last = {0,len(rows)-1},-float('inf')
        for i,row in enumerate(rows):
            boundary = i>0 and any((row['robots'][r]['owner_id'],row['robots'][r]['phase']) !=
                (rows[i-1]['robots'][r]['owner_id'],rows[i-1]['robots'][r]['phase']) for r in row['robots'])
            if boundary or row['time_s']-last>=screen_period_s:
                selected.add(i)
                last = row['time_s']
        # Resolve the earliest interference first so successive branches
        # extend a clear temporal prefix instead of undoing unrelated times.
        selected = sorted(selected)
    checked,minimum = 0,None
    required_checks=len(selected)*len(robot_ids)*(len(robot_ids)-1)//2
    for i in selected:
        row = rows[i]
        for a,b in combinations(robot_ids,2):
            answer = oracle(a,row['robots'][a],b,row['robots'][b])
            checked += 1
            minimum = answer['lower_bound_m'] if minimum is None else min(minimum,answer['lower_bound_m'])
            record = dict(time_s=row['time_s'],robot_a=a,robot_b=b,
                state_a=row['robots'][a],state_b=row['robots'][b],answer=answer)
            if on_record:
                on_record(record)
            if answer['status']!='clear':
                return dict(status=answer['status'],witness=record,checked_pairs=checked,
                    minimum_lower_bound_m=minimum,all_pairs_checked=False,
                    robot_ids=list(robot_ids),expected_pairs=required_checks)
    return dict(status='screen_clear' if screen_period_s else 'sampled_pair_clear',
        checked_pairs=checked,minimum_lower_bound_m=minimum,
        all_pairs_checked=screen_period_s is None and checked==required_checks,
        robot_ids=list(robot_ids),expected_pairs=required_checks)


def original_coarse_blocks(clock, *, begin_s=0., end_s=None, block_seconds=5.):
    """Original coarse grid in bounded time blocks, with no invented boundary.

    Each block ends on an existing command boundary at/after its target span.
    This keeps each affine subdivision bitwise equal to build_common_clock;
    an arbitrary five-second cut would change its grid and hence the witness.
    """
    from bisect import bisect_right
    from process_overlap_seeds import OriginalTimeline
    robots=tuple(sorted({e['robot_id']for e in clock['original_events']}))
    timeline=OriginalTimeline(clock['original_events'],robots)
    cmax=clock['Cmax_s'];end_s=cmax if end_s is None else min(cmax,end_s)
    if begin_s==cmax and end_s==cmax:
        yield [dict(time_s=cmax,robots={r:timeline.state(r,cmax,{})for r in robots})]
        return
    boundaries=sorted({0.,cmax,*[e['time_s']for e in clock['original_events']]})
    index=max(0,bisect_right(boundaries,begin_s)-1);previous=None
    while index<len(boundaries)-1 and boundaries[index]<=end_s:
        stop=min(len(boundaries)-1,max(index+1,bisect_left(boundaries,boundaries[index]+block_seconds)))
        block=timeline.interval_clock(robots,{},boundaries[index],boundaries[stop],coarse=True)
        rows=[]
        for row in block['rows']:
            at=row['time_s']
            if previous==at:continue
            previous=at
            if at<begin_s:continue
            if at>end_s:break
            rows.append(row)
        if rows:yield rows
        index=stop


def check_original_time_screen(clock, oracle, *, on_record=None, block_seconds=5.):
    """Exactly the old 0.1 s exclusion selection, streamed across blocks.

    Only rejection is returned here. A screen-clear outcome is never a full
    pair certificate and must go through the unchanged dense composer/check.
    """
    previous=None;last=-float('inf');checked=0;minimum=None
    for rows in original_coarse_blocks(clock,block_seconds=block_seconds):
        selected=[]
        for row in rows:
            boundary=previous is not None and any(
                (row['robots'][r]['owner_id'],row['robots'][r]['phase'])!=
                (previous['robots'][r]['owner_id'],previous['robots'][r]['phase'])for r in row['robots'])
            if boundary or row['time_s']-last>=.1:
                selected.append(row);last=row['time_s']
            elif row['time_s']==clock['Cmax_s']:
                selected.append(row)
            previous=row
        if not selected:continue
        result=check_pairs(dict(rows=selected),oracle,on_record=on_record)
        checked+=result['checked_pairs'];value=result['minimum_lower_bound_m']
        if value is not None:minimum=value if minimum is None else min(minimum,value)
        if result['status']!='sampled_pair_clear':
            return dict(result,checked_pairs=checked,minimum_lower_bound_m=minimum,all_pairs_checked=False)
    return dict(status='screen_clear',checked_pairs=checked,minimum_lower_bound_m=minimum,
        all_pairs_checked=False,screened_from_original_time_curves=True)


def schedule_prioritized_reservations(components, bridges, profile, oracle, *,
        priority_order=None,max_candidates=128,on_record=None,on_candidate=None,
        minimum_all_robot_processing_overlap_s=0.,start_delays_s=None,timing_incumbent=None,timing_seed=None):
    """Reserve complete earlier trajectories, then repair later air-node timing.

    Priorities govern whose time curve is fixed during each stage, never an
    instruction to wait for that arm's whole job list to finish. Partial stage
    checks are not whole-plan acceptance; final admission checks every execution-robot pair.
    """
    from math import isfinite
    from shared_route_common_time import fingerprint
    from process_overlap_seeds import OriginalTimeline
    robots=tuple(sorted(components['robot_chains']))
    order=tuple(priority_order or robots)
    if len(order)!=len(robots) or set(order)!=set(robots):
        raise ValueError('Reservation priority must contain each selected robot once')
    required=float(minimum_all_robot_processing_overlap_s)
    if not isfinite(required) or required<0:
        raise ValueError('Required common processing duration must be finite and nonnegative')
    delays={r:float((start_delays_s or {}).get(r,0.)) for r in robots};waits={}
    if any(not isfinite(v) or v<0 for v in delays.values()):
        raise ValueError('Reservation starts require finite nonnegative delays')
    trials=[];reservation_stages=[];reserved=[];last_proposal=None
    quantum=.025
    seed_delays={};seed_waits={}
    if timing_incumbent is not None:
        previous=timing_incumbent['execution'];proof=timing_incumbent['pair_result']
        clock=previous['common_clock'];pair=proof['selected_pair_result']
        if not(proof['status']=='pair_schedule_complete'and proof['pair_schedule_verified']and
            proof['selected_clock_sha256']==clock['clock_sha256']and pair['all_pairs_checked']and
            pair['checked_pairs']==expected_pair_checks(clock,profile.robot_ids)and clock['profile_id']==profile.profile_id and
            previous['execution_component_run_id']==components['run_id']):
            raise ValueError('Timing seed must bind a complete same-input joint execution')
        seed_delays=previous.get('start_delays_s',{})
        seed_waits=previous.get('air_node_waits_s',{})
    elif timing_seed is not None:
        if timing_seed['profile_id']!=profile.profile_id:
            raise ValueError('Numerical timing seed has a different rail/station profile')
        seed_delays=dict(timing_seed['start_delays_s']);seed_waits=deepcopy(timing_seed.get('air_node_waits_s',{}))
        if set(seed_delays)!=set(robots)or any(not isfinite(v)or v<0 for v in seed_delays.values()):
            raise ValueError('Numerical timing seed needs finite nonnegative starts for each current robot')

    def overlap(clock):
        active=set();last=total=0.
        for event in sorted(clock['original_events'],key=lambda e:(e['time_s'],e.get('sequence',0))):
            if event['event_code'] not in ('DISPENSE_START','DISPENSE_END'):continue
            if len(active)==len(robots):total+=event['time_s']-last
            if event['event_code']=='DISPENSE_START':active.add(event['robot_id'])
            else:active.discard(event['robot_id'])
            last=event['time_s']
        return total

    def evaluate(robot,changed,repair=None,*,final=False):
        nonlocal last_proposal
        index=len(trials);members=robots if final else tuple([*reserved,robot])
        raw=compose_execution(components,bridges,profile,start_delays_s=delays,
            air_node_waits_s=changed,events_only=not final,screening_only=True)
        if final and raw.get('common_clock') is None or not final and 'original_events'not in raw:
            raise ValueError('Reservation input requires all individual entry/exit connections')
        if final:
            proposal=raw;timeline=None
        else:
            events=raw['original_events'];timeline=OriginalTimeline(events,members)
            partial=dict(schema='priority_reservation_subset_clock/v1',
                profile_id=profile.profile_id,execution_component_run_id=components['run_id'],
                robot_ids=list(members),original_events=events,Cmax_s=raw['Cmax_s'],
                maximum_period_s=.1,maximum_joint_step_rad=.04,maximum_rail_step_m=.016,
                local_subset_only=True,joint_verified=False)
            partial['clock_sha256']=fingerprint(partial)
            proposal=dict(common_clock=partial,start_delays_s=dict(delays),
                air_node_waits_s=changed,accepted=False,joint_verified=False)
        checking_phase='reservation_screen'
        def record(row):
            if on_record:on_record(dict(candidate_index=index,
                clock_sha256=proposal['common_clock']['clock_sha256'],
                checking_phase=checking_phase,reservation_robot=robot,
                reserved_robot_ids=list(reserved),**row))
        def check(clock,screen=False):
            if timeline is not None:
                checked=0;minimum=None;begin=0.
                while begin<clock['Cmax_s']:
                    end=min(clock['Cmax_s'],begin+5.)
                    block=timeline.interval_clock(members,{},begin,end,coarse=screen)
                    answer=check_pairs(block,oracle,on_record=record)
                    checked+=answer['checked_pairs'];value=answer['minimum_lower_bound_m']
                    if value is not None:minimum=value if minimum is None else min(minimum,value)
                    if answer['status']!='sampled_pair_clear':
                        return dict(answer,checked_pairs=checked,minimum_lower_bound_m=minimum)
                    begin=end
                return dict(status='screen_clear'if screen else'sampled_pair_clear',
                    checked_pairs=checked,minimum_lower_bound_m=minimum,all_pairs_checked=not screen,
                    sampled_in_time_blocks_s=5.,all_original_member_nodes_included=True)
            local=dict(clock,robot_ids=list(members),rows=[dict(row,robots={r:row['robots'][r]for r in members})
                for row in clock['rows']])
            return check_pairs(local,oracle,screen_period_s=.1 if screen else None,on_record=record)
        result=check(proposal['common_clock'],True)
        if result['status']=='screen_clear':
            if final:
                proposal=compose_execution(components,bridges,profile,start_delays_s=delays,
                    air_node_waits_s=changed)
            else:
                partial=dict(proposal['common_clock'],maximum_period_s=.025,
                    maximum_joint_step_rad=.01,maximum_rail_step_m=.004)
                partial.pop('clock_sha256',None);partial['clock_sha256']=fingerprint(partial)
                proposal=dict(proposal,common_clock=partial)
            checking_phase='reservation_full' if not final else 'full'
            result=check(proposal['common_clock'])
        common_s=overlap(proposal['common_clock'])
        clear=result['status']=='sampled_pair_clear' and result['all_pairs_checked']
        if final and clear and common_s+1e-9<required:
            result=dict(status='required_processing_overlap_not_met',
                all_pairs_checked=False,checked_pairs=result['checked_pairs'],
                required_all_robot_processing_s=required,actual_all_robot_processing_s=common_s)
            clear=False
        if clear and not final:
            result=dict(result,status='reserved_prior_robots_clear',all_pairs_checked=False,
                all_reserved_pairs_checked=True,reserved_subset_robot_ids=list(members))
        proposal['start_delays_s']=dict(delays);last_proposal=proposal
        trial=dict(candidate_index=index,phase='priority_reservation_final' if final else 'priority_reservation_stage',
            reservation_robot=robot,reserved_robot_ids=list(reserved),Cmax_s=proposal['common_clock']['Cmax_s'],
            start_delays_s=dict(delays),air_node_waits_s=deepcopy(changed),pair_result=result,
            clock_sha256=proposal['common_clock']['clock_sha256'],repair_source=repair,
            first_feasible=bool(final and clear and not any(t['first_feasible']for t in trials)),
            improves_incumbent=bool(final and clear and not any(t['improves_incumbent']and
                t['Cmax_s']<proposal['common_clock']['Cmax_s']-1e-9 for t in trials)),
            processing_overlap=dict(all_robots_processing_s=common_s),
            required_all_robot_processing_overlap_s=required)
        trials.append(trial)
        if on_candidate:on_candidate(trial,proposal)
        return trial,proposal,clear

    for robot in order:
        if not reserved:
            if robot in seed_waits:waits[robot]=deepcopy(seed_waits[robot])
            reserved.append(robot)
            reservation_stages.append(dict(robot_id=robot,status='first_time_curve_reserved',
                prior_robot_ids=[],entire_arm_serialization=False))
            continue
        frontier=[];seen=set();serial=0;accepted_stage=False
        initial_waits=deepcopy(waits)
        if robot in seed_waits:initial_waits[robot]=deepcopy(seed_waits[robot])
        starts={delays[robot]}
        if robot in seed_delays:
            starts.update(round(round(seed_delays[robot]*fraction/quantum)*quantum,9)for fraction in(.25,.5,.75,1.))
        seed_probes=[(deepcopy(initial_waits),dict(type='earlier_start_or_retained_timing_probe',
            source_same_input_incumbent=timing_incumbent is not None,
            numeric_seed_source_run_id=(timing_seed or {}).get('source_run_id'),
            acceptance_inherited=False),start)
            for start in sorted(starts)]
        acceptance_slots=2 if timing_incumbent is not None else 1
        while (seed_probes or frontier) and len(trials)<max_candidates-acceptance_slots:
            if seed_probes:changed,repair,start=seed_probes.pop(0)
            else:_,_,changed,repair,start=heappop(frontier)
            delays[robot]=start
            key=(round(start,9),repr(sorted((r,o,int(i),round(v,9))
                for r,owners in changed.items()for o,nodes in owners.items()for i,v in nodes.items()if v)))
            if key in seen:continue
            seen.add(key)
            trial,proposal,clear=evaluate(robot,changed,repair)
            if clear:
                waits=changed;accepted_stage=True
                reservation_stages.append(dict(robot_id=robot,status='reserved_with_prior_time_curves',
                    prior_robot_ids=list(reserved),source_candidate_index=trial['candidate_index'],
                    entire_arm_serialization=False))
                reserved.append(robot);break
            witness=trial['pair_result'].get('witness')
            if not witness or robot not in (witness['robot_a'],witness['robot_b']):continue
            side='a'if witness['robot_a']==robot else'b';other_side='b'if side=='a'else'a'
            peer=witness['robot_'+other_side];state=witness['state_'+side]
            peer_state=witness['state_'+other_side];at=witness['time_s']
            # A completed reserved arm never releases its final occupancy by
            # adding delay to the later arm; return this branch to priority/path repair.
            if str(peer_state['owner_id']).startswith('@terminal:'):continue
            events=proposal['common_clock']['original_events']
            own=[e for e in events if e['robot_id']==robot]
            other=[e for e in events if e['robot_id']==peer]
            wait_starts={};elapsed_wait=0.
            for event in own:
                if event['event_code']=='WAIT_START':wait_starts[event['owner_id']]=event['time_s']
                elif event['event_code']=='WAIT_END':
                    begin=wait_starts.pop(event['owner_id'],event['time_s'])
                    elapsed_wait+=max(0.,min(at,event['time_s'])-min(at,begin))
            # Compare advancement along the unchanged route, excluding time
            # spent waiting. A later collision caused only by a larger delay
            # is not a longer verified motion prefix.
            route_progress=max(0.,at-elapsed_wait)
            release=max((e['time_s']for e in other if e['owner_id']==peer_state['owner_id']),default=at)
            releases={release}
            next_exit=min((e['time_s']for e in other if e['event_code']=='AIR_MOVE_END'and e['time_s']>release+1e-9),default=None)
            if next_exit is not None:releases.add(next_exit)
            blocked=next((e for e in own if e['event_code']=='WAIT_START'and
                e['owner_id']==state['owner_id']and'air_source_node_index'in e),None)
            limit=blocked['time_s']if blocked else at-1e-9
            nodes=[e for e in own if e['event_code']=='PATH_SAMPLE'and
                'air_source_node_index'in e and e['time_s']<=limit]
            if blocked:nodes=[e for e in nodes if(e['air_owner_id'],e['air_source_node_index'])!=
                (blocked['air_owner_id'],blocked['air_source_node_index'])]
            if not nodes:continue
            choices=[]
            for back in (0.,.1,.5,1.,3.):
                earlier=[e for e in nodes if e['time_s']<=nodes[-1]['time_s']-back+1e-9]
                if earlier:choices.append(earlier[-1])
            choices.append(next(e for e in nodes if e['air_owner_id']==nodes[-1]['air_owner_id']))
            choices.append(nodes[0])
            for node in {(e['air_owner_id'],e['air_source_node_index']):e for e in choices}.values():
                candidate=deepcopy(changed);moved=0.
                if blocked:
                    moved=candidate.get(robot,{}).get(blocked['air_owner_id'],{}).pop(str(blocked['air_source_node_index']),0.)
                durations={moved}if blocked else{max(quantum,end-reference+quantum)
                    for end in releases for reference in(at,node['time_s'])}
                for duration in durations:
                    value=ceil((duration-1e-10)/quantum)*quantum
                    if value<=0:continue
                    proposed=deepcopy(candidate);target=proposed.setdefault(robot,{}).setdefault(node['air_owner_id'],{})
                    index=str(node['air_source_node_index']);target[index]=target.get(index,0.)+value
                    serial+=1
                    total=sum(v for owners in proposed.get(robot,{}).values()for v in owners.values())
                    meta=dict(parent_candidate_index=trial['candidate_index'],robot_id=robot,
                        conflicting_robot_id=peer,witness_time_s=at,
                        reserved_motion_release_s=release,air_owner_id=node['air_owner_id'],
                        air_source_node_index=node['air_source_node_index'],added_wait_s=value,
                        relocated_blocked_wait=bool(blocked),prior_time_curves_unchanged=True)
                    heappush(frontier,((-route_progress,total),serial,proposed,meta,start))
            # Keep timing alternatives of multiple safe locations rather than
            # spending the stage on every numerical wait duration.
            if len(frontier)>48:frontier=sorted(frontier)[:48]
        if not accepted_stage:break

    complete=None
    new_reservation_complete=False;incumbent_rechecked=False
    if len(reserved)==len(robots) and len(trials)<max_candidates-(1 if timing_incumbent else 0):
        trial,proposal,clear=evaluate(order[-1],waits,final=True)
        if clear:complete=(trial,proposal);new_reservation_complete=True
    # Keep the whole known plan intact while trying locally earlier prefixes.
    # If a later stage cannot extend them, recheck that complete old clock;
    # a stored path count or local prefix never replaces whole-plan admission.
    if timing_incumbent is not None and (complete is None or
            complete[1]['common_clock']['Cmax_s']>timing_incumbent['execution']['common_clock']['Cmax_s']+1e-9):
        delays={r:float(seed_delays.get(r,0.))for r in robots};waits=deepcopy(seed_waits)
        trial,proposal,clear=evaluate(order[-1],waits,dict(
            type='rechecked_complete_incumbent_after_priority_attempt',
            prior_partial_reservation_discarded=True,acceptance_inherited=False),final=True)
        incumbent_rechecked=True
        if clear:complete=(trial,proposal)
    result=dict(status='pair_schedule_complete'if complete else'pending_temporal_or_route_repair',
        method='incremental_priority_space_time_reservations',priority_order=list(order),
        known_timing_seed_used=timing_incumbent is not None or timing_seed is not None,acceptance_inherited=False,
        numerical_timing_seed_source_run_id=(timing_seed or {}).get('source_run_id'),
        new_reservation_attempt_complete=new_reservation_complete,
        whole_incumbent_preserved=timing_incumbent is not None,
        whole_incumbent_rechecked=incumbent_rechecked,
        reservation_stages=reservation_stages,trials=trials,pair_schedule_verified=bool(complete),
        required_all_robot_processing_overlap_s=required,accepted=False,joint_verified=False,
        static_sampling_completion_required=True,geometry_queries=oracle.queries,reused_pair_queries=oracle.reused,
        original_motion_preserved=True,continuous_dispensing_preserved=True,entire_arm_serialization=False,
        candidate_budget_exhausted=len(trials)>=max_candidates-1,
        next_required_action=None if complete else'Revise the local priority or spatial connection using the recorded conflict; no task unreachability is inferred')
    if complete:
        trial,proposal=complete
        result.update(selected_execution=proposal,selected_candidate_index=trial['candidate_index'],
            selected_pair_result=trial['pair_result'],selected_clock_sha256=trial['clock_sha256'],
            selection_source='rechecked_incumbent_upper_bound'if incumbent_rechecked else'new_priority_reservation',
            timing_changed_from_incumbent=timing_incumbent is not None and
                proposal['common_clock']['clock_sha256']!=timing_incumbent['execution']['common_clock']['clock_sha256'])
    return result


def schedule_execution(components, bridges, profile, oracle, *, max_candidates=128,
                       on_record=None,on_candidate=None,incumbent=None,repair_seed=None,
                       minimum_all_robot_processing_overlap_s=0.,
                       handoff_for_processing=False,optimization_deadline_s=None,makespan_bound_s=None,
                       prefer_timing_hints=False,proposal_ranker=None):
    """Retain a feasible clock and improve fixed-path coordination locally.

    Priorities supply a feasible upper bound.  Repairs can wait at original
    gun-off path nodes, but never interrupt a dispensing segment.  Every new
    accepted clock still checks every execution-robot pair at every required sample.
    """
    from itertools import permutations
    from math import isfinite

    configured_ranker=proposal_ranker
    if getattr(proposal_ranker,'disabled_reason',None):
        proposal_ranker=None
    minimum_overlap=float(minimum_all_robot_processing_overlap_s)
    if not isfinite(minimum_overlap) or minimum_overlap<0:
        raise ValueError('Required all-robot processing overlap must be finite and nonnegative')

    if makespan_bound_s is not None and (not isfinite(makespan_bound_s) or makespan_bound_s<0):
        raise ValueError('Finite nonnegative complete-cycle bound required')
    dominance_pruned=[]
    query_budget_exhausted=False
    unfinished_candidate=None

    def optimization_finished():
        return query_budget_exhausted or (optimization_deadline_s is not None and perf_counter()>=optimization_deadline_s)

    initial = compose_execution(components,bridges,profile,screening_only=True,rejection_curves=True)
    if initial.get('common_clock') is None:
        return initial
    robots = tuple(sorted(components['robot_chains']))
    if set(robots)!=set(profile.robot_ids):raise ValueError('Execution chains must cover the complete current robot roster')
    processing_robots = tuple(r for r in robots if components['robot_chains'][r])
    base_completion = {e['robot_id']:e['time_s'] for e in initial['common_clock']['original_events']
                       if e['event_code']=='EXECUTION_END'}
    quantum = .025
    trials, improvements, wait_feedback = [], [], []
    hold_rejections = []
    seen, conflict_edges = set(), set()
    conflict_sources = []
    selected = first_feasible = selected_result = None
    selected_index = None
    selected_score = None
    last_proposal = None
    frontier,queued = [],set()
    family_expansions = {}
    branch_expansions,untried_representatives = {},{}
    deferred_repair_roots_after_budget=[]
    local_processing_repair_records=[]
    local_release_records=[]

    # The caller can preload exact pair observations from an earlier search.
    # Only actual conflicts create an edge; unresolved distance does not.
    for key,answer in oracle.results.items():
        if answer.get('status')=='conflict' and key[0] in robots and key[3] in robots:
            conflict_edges.add(tuple(sorted((key[0],key[3]))))
    retained_edges = sorted(conflict_edges)

    def signature(delays):
        return tuple(int(round(delays.get(r,0.)/quantum)) for r in robots)

    def normalized(ticks):
        return {r:round(max(0,int(ticks[i]))*quantum,9) for i,r in enumerate(robots)}

    def air_signature(waits):
        return tuple(sorted((r,owner,int(i),int(round(seconds/quantum)))
            for r,owners in waits.items() for owner,nodes in owners.items()
            for i,seconds in nodes.items() if seconds>0))

    def schedule_signature(delays,air_waits):
        return signature(delays),air_signature(air_waits)

    def total_wait(delays,air_waits):
        return sum(delays.values())+sum(seconds for owners in air_waits.values()
            for nodes in owners.values() for seconds in nodes.values())

    def predicted_cmax(delays,air_waits):
        return max(base_completion[r]+delays.get(r,0.)+sum(seconds
            for nodes in air_waits.get(r,{}).values() for seconds in nodes.values()) for r in robots)

    def allowed_cmax():
        return min(float('inf') if makespan_bound_s is None else makespan_bound_s,
            float('inf') if selected is None else selected['common_clock']['Cmax_s'])

    # Only explicitly identified, locally checked processing combinations
    # supply synchronization targets.  Determine predecessor nodes from the
    # actual zero-wait event order, including equal-time air/process boundaries.
    base_events=initial['common_clock']['original_events']
    target_seeds={}
    for hint_index,source in enumerate(components.get('start_delay_hint_sources',[])):
        tasks=source.get('selected_tasks',{})
        if source.get('type')not in('actual_processing_overlap','numeric_processing_overlap') or len(processing_robots)<2 or set(tasks)!=set(processing_robots):
            continue
        hints=components.get('start_delay_hints_s',[])
        if hint_index>=len(hints) or set(hints[hint_index])!=set(robots):
            continue
        starts={}
        for robot in processing_robots:
            task=tasks[robot]
            matches=[e for e in base_events if e['robot_id']==robot and
                e['event_code']=='DISPENSE_START' and e['seam_id']==task['task_id'] and
                e['owner_id']==task['mode_id']]
            if len(matches)!=1:
                break
            starts[robot]=matches[0]
        if len(starts)!=len(processing_robots):
            continue
        seed_ticks=signature(hints[hint_index])
        seed_delays=hints[hint_index] if source.get('exact_release_times') else normalized(seed_ticks)
        seed_process_start_s={r:starts[r]['time_s']+seed_delays[r] for r in processing_robots}
        wait_hints=components.get('start_air_node_wait_hints_s',[])
        if hint_index<len(wait_hints) and wait_hints[hint_index]:
            seed_events=compose_execution(components,bridges,profile,
                start_delays_s=hints[hint_index],air_node_waits_s=wait_hints[hint_index],
                events_only=True)['original_events']
            seed_process_start_s={e['robot_id']:e['time_s'] for e in seed_events
                if e['event_code']=='DISPENSE_START' and
                e['seam_id']==tasks[e['robot_id']]['task_id'] and
                e['owner_id']==tasks[e['robot_id']]['mode_id']}
        target_seeds[hint_index]=dict(tasks={r:tasks[r]['task_id'] for r in processing_robots},
            seed_ticks=seed_ticks,starts=starts,seed_process_start_s=seed_process_start_s)

    def processing_target(repair):
        repair=repair or {}
        if repair.get('local_processing_target')is not None:return repair['local_processing_target']
        hint_index=repair.get('start_delay_hint_index')
        if hint_index is None:
            root=repair.get('root_candidate_index')
            if root is not None and 0<=root<len(trials):
                source=trials[root].get('repair_source')or{}
                if source.get('local_processing_target')is not None:return source['local_processing_target']
                hint_index=source.get('start_delay_hint_index')
        return target_seeds.get(hint_index)

    def processing_overlap(clock):
        events = sorted((e for e in clock['original_events']
                         if e['event_code'] in ('DISPENSE_START','DISPENSE_END')),
                        key=lambda e:(e['time_s'],e.get('sequence',0)))
        active,last,multiple,four = set(),0.,0.,0.
        for event in events:
            dt = max(0.,event['time_s']-last)
            if len(active)>=2:
                multiple += dt
            if processing_robots and active==set(processing_robots):
                four += dt
            if event['event_code']=='DISPENSE_START':
                active.add(event['robot_id'])
            else:
                active.discard(event['robot_id'])
            last = event['time_s']
        return dict(at_least_two_processing_s=multiple,all_robots_processing_s=four)

    def objective(clock,overlap,delays,air_waits):
        return (round(clock['Cmax_s'],9),-round(overlap['all_robots_processing_s'],9),
                -round(overlap['at_least_two_processing_s'],9),round(total_wait(delays,air_waits),9))

    def finish_schedule(handoff=None):
        result = dict(status='pair_schedule_complete' if selected is not None else 'pending_temporal_or_route_repair',
            method='feasible_upper_bound_then_original_air_node_coordination',trials=trials,
            required_all_robot_processing_overlap_s=minimum_overlap,
            improvement_records=improvements,retained_conflict_pairs=[list(e) for e in retained_edges],
            discovered_conflict_pairs=conflict_sources,final_conflict_pairs=[list(e) for e in sorted(conflict_edges)],
            endpoint_hold_feedback=wait_feedback,pair_schedule_verified=selected is not None,
            proposed_hold_conflicts=hold_rejections,
            accepted=False,joint_verified=False,static_sampling_completion_required=True,
            geometry_queries=oracle.queries,reused_pair_queries=oracle.reused,
            task_unreachability_proven=False,global_optimality_claimed=False,
            original_motion_preserved=True,continuous_dispensing_preserved=True,
            waiting_locations='original_initial_poses_and_original_gun_off_path_nodes',
            local_frontier_remaining=len(frontier),
            untried_repair_representatives_remaining=len(untried_representatives),
            deferred_repair_roots_after_candidate_budget=sorted(set(deferred_repair_roots_after_budget)),
            local_processing_alignment=local_processing_repair_records,
            local_conflict_release_probes=local_release_records,
            evaluated_repair_branch_counts=[dict(root_candidate_index=root,repair_branch_class=kind,
                evaluated_candidates=count) for (root,kind),count in sorted(branch_expansions.items())],
            candidate_budget_exhausted=len(trials)>=max_candidates,
            optimization_budget_exhausted=optimization_finished(),
            search_stopped_by_query_budget=query_budget_exhausted,unfinished_candidate=unfinished_candidate,
            optimization_budget_scope='wall deadline soft between candidates; query budget interrupts unfinished checks')
        result['temporal_neural_ranking']=(configured_ranker.summary()if configured_ranker is not None else None)
        if makespan_bound_s is not None:
            result.update(makespan_bound_s=makespan_bound_s,dominance_pruned_proposals=dominance_pruned,
                bound_scope='numeric objective bound only; no assignment or clock acceptance inherited')
        if selected is not None:
            result.update(selected_execution=selected,selected_candidate_index=selected_index,
                selected_pair_result=selected_result,
                selected_clock_sha256=selected['common_clock']['clock_sha256'],
                first_feasible_execution=first_feasible,
                first_feasible_candidate_index=next(t['candidate_index'] for t in trials if t['first_feasible']))
        else:
            result['next_required_action'] = ('Plan and verify alternative gun-off waiting locations or '
                'spatial routes using the recorded conflict states; this bounded start-delay search '
                'does not establish that the fixed paths or tasks are unreachable.')
        if handoff is not None:
            result['processing_feedback_handoff']=handoff
        return result

    def evaluate(delays,phase,priority=None,air_waits=None,repair=None,*,exact_release_times=False):
        nonlocal selected,first_feasible,selected_result,selected_index,selected_score,last_proposal
        nonlocal query_budget_exhausted,unfinished_candidate
        if optimization_finished():return None
        air_waits = deepcopy(air_waits or {})
        ticks = signature(delays)
        key = (('exact',tuple(float(delays.get(r,0.))for r in robots),air_signature(air_waits))
               if exact_release_times else schedule_signature(delays,air_waits))
        if key in seen or len(trials)>=max_candidates:
            return None
        seen.add(key)
        delays = ({r:float(delays.get(r,0.))for r in robots}if exact_release_times else normalized(ticks))
        if any(not isfinite(v)or v<0 for v in delays.values()):
            raise ValueError('Finite nonnegative explicit release times required')
        lower=predicted_cmax(delays,air_waits)
        if lower>allowed_cmax()+1e-9:
            dominance_pruned.append(dict(phase=phase,predicted_Cmax_s=lower,upper_bound_s=allowed_cmax(),
                start_delays_s=delays,air_node_waits_s=air_waits,geometry_queries_issued=0))
            return None
        if not any(delays.values()) and not air_signature(air_waits):
            proposal=initial
        else:
            from shared_route_common_time import fingerprint
            raw=compose_execution(components,bridges,profile,start_delays_s=delays,
                air_node_waits_s=air_waits,events_only=True)
            # This explicit descriptor identifies the complete source time
            # curves, not a partly materialized or accepted common clock.
            rejection=dict(schema='original_time_curve_screen/v1',
                profile_id=profile.profile_id,Cmax_s=raw['Cmax_s'],
                original_events=raw['original_events'],rejection_time_curves_only=True,
                accepted=False,joint_verified=False)
            rejection['clock_sha256']=fingerprint(rejection)
            proposal=dict(raw,common_clock=rejection,screening_only=True)
        proposal['start_delays_s'] = delays
        last_proposal = proposal
        clock = proposal['common_clock']
        candidate_index = len(trials)
        checking_phase = 'screen'
        checked_by_phase=dict(screen=0,full=0)
        minimum_by_phase=dict(screen=None,full=None)
        last_checked_time_s=None
        def record(row):
            nonlocal last_checked_time_s
            checked_by_phase[checking_phase]+=1
            lower=row['answer']['lower_bound_m']
            previous=minimum_by_phase[checking_phase]
            minimum_by_phase[checking_phase]=lower if previous is None else min(previous,lower)
            last_checked_time_s=row['time_s']
            if on_record:
                on_record(dict(candidate_index=candidate_index,clock_sha256=clock['clock_sha256'],
                               checking_phase=checking_phase,**row))
        overlap = processing_overlap(clock)
        # An independent presentation batch may explicitly require common
        # dispensing. A time-only rejection creates no geometric evidence;
        # ordinary whole-station Cmax optimization keeps the default zero.
        required_overlap_met = overlap['all_robots_processing_s']+1e-9>=minimum_overlap
        try:
            result=None
            if not required_overlap_met:
                result=dict(status='required_processing_overlap_not_met',
                            checked_pairs=0,all_pairs_checked=False,geometry_evaluated=False,
                            required_all_robot_processing_s=minimum_overlap,
                            actual_all_robot_processing_s=overlap['all_robots_processing_s'])
            elif phase=='start_delay_hint' and exact_release_times:
                source=components['start_delay_hint_sources'][repair['start_delay_hint_index']]
                forecasts=source.get('temporal_neural_ranking',{}).get('forecast_pair_checks',[])
                # Only skip an inferior schedule once a full pair check has
                # already passed. Compare actual events, never model scores.
                if selected_score is not None and objective(clock,overlap,delays,air_waits)>=selected_score:
                    result=dict(status='non_improving_timing',geometry_evaluated=False,
                        checked_pairs=0,all_pairs_checked=False,retained_candidate_index=selected_index)
                elif source.get('protected_tasks') and forecasts:
                    from sdk_paired_windows import ranked_conflict
                    result=ranked_conflict(clock,forecasts,oracle,record)
            if result is None:
                result=check_original_time_screen(clock,oracle,on_record=record)
            if result['status']=='screen_clear':
                proposal=compose_execution(components,bridges,profile,start_delays_s=delays,air_node_waits_s=air_waits)
                proposal['start_delays_s']=delays
                last_proposal=proposal
                clock=proposal['common_clock']
                checking_phase = 'full'
                last_checked_time_s=None
                result = check_pairs(clock,oracle,on_record=record)
        except PairQueryBudgetPending as exc:
            query_budget_exhausted=True
            result=dict(status='query_budget_pending',all_pairs_checked=False,
                checked_pairs=checked_by_phase[checking_phase],
                minimum_lower_bound_m=minimum_by_phase[checking_phase],
                completed_pair_records_by_phase=dict(checked_by_phase),
                checking_phase=checking_phase,budget_reason=str(exc),last_checked_time_s=last_checked_time_s)
            unfinished_candidate=dict(candidate_index=candidate_index,phase=phase,
                clock_sha256=clock['clock_sha256'],Cmax_s=clock['Cmax_s'],**result)
        overlap = processing_overlap(clock)
        # Makespan remains primary.  At equal makespan prefer more concurrent
        # processing, then less total waiting; this is a local improvement rule.
        score = objective(clock,overlap,delays,air_waits)
        passed = result['status']=='sampled_pair_clear' and result.get('all_pairs_checked',False)
        first = passed and first_feasible is None
        improved = passed and (selected_score is None or score<selected_score)
        trial = dict(candidate_index=candidate_index,Cmax_s=clock['Cmax_s'],
            phase=phase,priority_order=list(priority) if priority else None,
            start_delays_s=delays,air_node_waits_s=air_waits,pair_result=result,
            clock_sha256=clock['clock_sha256'],processing_overlap=overlap,
            first_feasible=first,improves_incumbent=improved,repair_source=repair)
        trial['required_all_robot_processing_overlap_s']=minimum_overlap
        trial['exact_release_times']=exact_release_times
        target=processing_target(repair)
        if target is not None:
            actual={e['robot_id']:e['time_s'] for e in clock['original_events']
                if e['event_code']=='DISPENSE_START' and
                e['seam_id']==target['tasks'].get(e['robot_id'])}
            shifts={r:actual[r]-target['seed_process_start_s'][r] for r in target['tasks']}
            uniform=max(shifts.values())-min(shifts.values())<=1e-8
            trial['target_processing_alignment']=dict(target_task_ids=target['tasks'],
                actual_start_s=actual,shift_from_seed_s=shifts,
                relative_start_times_preserved=uniform,
                common_shift_s=round(next(iter(shifts.values())),9) if uniform else None,
                full_chain_verification_required=True)
        trials.append(trial)
        if first:
            first_feasible = proposal
        if improved:
            improvements.append(dict(candidate_index=candidate_index,
                previous_candidate_index=selected_index,Cmax_s=clock['Cmax_s'],
                start_delays_s=delays,air_node_waits_s=air_waits,processing_overlap=overlap,
                clock_sha256=clock['clock_sha256']))
            selected,selected_result,selected_index,selected_score = proposal,result,candidate_index,score
        if result.get('status')=='conflict':
            witness = result['witness']
            edge = tuple(sorted((witness['robot_a'],witness['robot_b'])))
            if edge not in conflict_edges:
                conflict_edges.add(edge)
                conflict_sources.append(dict(pair=list(edge),candidate_index=candidate_index,
                                             time_s=witness['time_s']))
            for side in ('a','b'):
                state = witness['state_'+side]
                owner = str(state.get('owner_id',''))
                if owner.startswith(('@initial:','@terminal:')):
                    wait_feedback.append(dict(candidate_index=candidate_index,
                        robot_id=witness['robot_'+side],pair=list(edge),time_s=witness['time_s'],
                        hold_location='initial' if owner.startswith('@initial:') else 'terminal',
                        q7=state['q7'],tool_symbol=state['tool_symbol'],
                        reason='Fixed endpoint hold obstructs this candidate; change the start order, '
                               'or explicitly plan and check a different gun-off waiting location.',
                        fixed_route_infeasibility_proven=False))
        if on_candidate:
            on_candidate(trial,proposal)
        return trial

    # A caller may hand back the actual previously selected execution/result.
    # Keep that proven clock unchanged while trying new timings.  The source
    # observation cache is still supplied separately through the pair oracle.
    if incumbent is not None:
        execution,proof = incumbent['execution'],incumbent['pair_result']
        clock = execution['common_clock'];pair = proof['selected_pair_result']
        if not(proof['status']=='pair_schedule_complete' and proof['pair_schedule_verified'] and
               proof['selected_clock_sha256']==clock['clock_sha256'] and pair['all_pairs_checked'] and
               pair['checked_pairs']==expected_pair_checks(clock,profile.robot_ids) and
               execution['execution_component_run_id']==components['run_id'] and
               clock['profile_id']==profile.profile_id and
               sorted(execution['selected_bridge_path_ids'])==sorted(initial['selected_bridge_path_ids'])):
            raise ValueError('Incumbent does not bind a complete pair result to this execution')
        overlap = processing_overlap(clock)
        if overlap['all_robots_processing_s']+1e-9<minimum_overlap:
            raise ValueError('Retained incumbent does not satisfy required common processing overlap')
        delays = execution.get('start_delays_s',{})
        air_waits = execution.get('air_node_waits_s',{})
        selected = first_feasible = execution
        selected_result,selected_index = pair,0
        selected_score = (round(clock['Cmax_s'],9),-round(overlap['all_robots_processing_s'],9),
            -round(overlap['at_least_two_processing_s'],9),round(total_wait(delays,air_waits),9))
        trial = dict(candidate_index=0,Cmax_s=clock['Cmax_s'],phase='retained_verified_incumbent',
            start_delays_s=delays,air_node_waits_s=air_waits,pair_result=pair,
            clock_sha256=clock['clock_sha256'],processing_overlap=overlap,first_feasible=True,
            improves_incumbent=True,geometry_requeried=False)
        trials.append(trial);seen.add(schedule_signature(delays,air_waits))
        improvements.append(dict(candidate_index=0,previous_candidate_index=None,
            Cmax_s=clock['Cmax_s'],start_delays_s=delays,air_node_waits_s=air_waits,
            processing_overlap=overlap,clock_sha256=clock['clock_sha256'],retained_verified=True))
        if on_candidate:
            on_candidate(trial,execution)

    hint_runs=[]
    def reduce_waits(*,max_new_candidates=None,conflict_runs=None):
        stop_at=(max_candidates if max_new_candidates is None else
                 min(max_candidates,len(trials)+max_new_candidates))
        while selected is not None and len(trials)<stop_at and not optimization_finished():
            delays=selected['start_delays_s'];air_waits=selected.get('air_node_waits_s',{})
            candidates={}
            for robot in robots:
                ticks=signature(delays)[robots.index(robot)]
                for target in {0,ticks//2,3*ticks//4}:
                    if target<ticks:
                        changed=dict(delays);changed[robot]=target*quantum
                        candidates[schedule_signature(changed,air_waits)]=(changed,air_waits)
            for robot,owner,index,ticks in air_signature(air_waits):
                for target in {0,ticks//2,3*ticks//4}:
                    if target<ticks:
                        changed=deepcopy(air_waits);changed[robot][owner][str(index)]=target*quantum
                        candidates[schedule_signature(delays,changed)]=(delays,changed)
            candidates={k:v for k,v in candidates.items() if k not in seen}
            if not candidates:
                break
            improved=False
            for delays,waits in sorted(candidates.values(),key=lambda v:(predicted_cmax(*v),total_wait(*v))):
                if len(trials)>=stop_at or optimization_finished():break
                trial=evaluate(delays,'reduce_initial_or_air_wait',air_waits=waits)
                if trial and conflict_runs is not None and trial['pair_result']['status']=='conflict':
                    conflict_runs.append((trial,last_proposal))
                if trial and trial['improves_incumbent']:
                    improved=True;break
            if not improved:break

    # Test existing incumbent wait reductions before unrelated seed families.
    # Retain actual conflicts for the ordinary downstream repair frontier.
    if incumbent is not None and not prefer_timing_hints:
        reduce_waits(max_new_candidates=12,conflict_runs=hint_runs)

    if repair_seed is not None:
        trial=evaluate(repair_seed['start_delays_s'],'continued_conflict_candidate',
            air_waits=repair_seed.get('air_node_waits_s',{}),repair=dict(
                start_delay_hint_index=repair_seed.get('start_delay_hint_index'),
                source_candidate=repair_seed['source_candidate'],inherited_acceptance=False))
        if trial is not None:
            hint_runs.append((trial,last_proposal))
    for hint_index,hint in enumerate([] if repair_seed is not None else components.get('start_delay_hints_s',[])):
        if len(trials)>=max_candidates or optimization_finished():
            break
        if set(hint)!=set(robots) or any(type(v) not in (int,float) or not isfinite(v) or v<0 for v in hint.values()):
            raise ValueError('Start-delay hint requires finite nonnegative seconds for all current robots')
        # A retained upper bound does not remove new task-overlap seeds from
        # the search. Hints contribute numeric coordinates, never acceptance;
        # all current paths and all six pairs are evaluated anew.
        wait_hints=components.get('start_air_node_wait_hints_s',[])
        initial_air_waits=wait_hints[hint_index] if hint_index<len(wait_hints) else {}
        hint_sources=components.get('start_delay_hint_sources',[])
        exact=(hint_index<len(hint_sources)and hint_sources[hint_index].get('exact_release_times')is True)
        trial=evaluate(hint,'start_delay_hint',air_waits=initial_air_waits,repair=dict(
            start_delay_hint_index=hint_index,not_verified_for_this_run=True,
            inherited_acceptance=False),exact_release_times=exact)
        if trial is not None:
            hint_runs.append((trial,last_proposal))
    baseline_trial = None if repair_seed is not None else evaluate({},'simultaneous_start')
    # At most 24 priorities for a fixed four-robot conflict graph.  Newly
    # observed edges regenerate the small seed set; exact schedules are never
    # revisited.  Nonadjacent robots are allowed to start concurrently.
    while (selected is None and len(trials)<max_candidates and not optimization_finished() and
           not (minimum_overlap>0 and (repair_seed is not None or
                any(processing_target(trial.get('repair_source')) for trial,_ in hint_runs)))):
        seeds = {}
        for priority in permutations(robots):
            delays = {}
            for robot in priority:
                end = max((delays[earlier]+base_completion[earlier]+quantum
                           for earlier in delays
                           if tuple(sorted((robot,earlier))) in conflict_edges),default=0.)
                delays[robot] = ceil((end-1e-10)/quantum)*quantum
            key = schedule_signature(delays,{})
            if key not in seen:
                seeds.setdefault(key,(delays,priority))
        if not seeds:
            break
        delays,priority = min(seeds.values(),key=lambda item:(
            max(item[0][r]+base_completion[r] for r in robots),sum(item[0].values()),item[1]))
        evaluate(delays,'feasible_priority_seed',priority)

    # A complete incumbent and a witnessed processing-window conflict are
    # sufficient to enter the dedicated repair; no fixed candidate number is
    # assumed. The caller resumes ordinary improvement if this repair fails.
    if handoff_for_processing and selected is not None and len(processing_robots)>=2 and not optimization_finished():
        if processing_overlap(selected['common_clock'])['all_robots_processing_s']<1.-1e-9:
            from reservation_progress_feedback import select_processing_feedback_seed
            seed=select_processing_feedback_seed(components,dict(trials=trials),minimum_overlap_s=1.)
            if seed is not None:
                return finish_schedule(dict(
                    reason='complete_incumbent_and_actual_processing_counterexample_available',
                    completed_candidate_count=len(trials),
                    remaining_candidate_budget=max(0,max_candidates-len(trials)),
                    source_candidate_index=seed['trial']['candidate_index'],
                    retained_incumbent_clock_sha256=selected['common_clock']['clock_sha256'],
                    joint_acceptance_inherited=False))

    # A bounded local frontier uses actual first-conflict witnesses.  It is
    # distinct from broad equal-makespan operation-wait enumeration: each edge
    # chooses an actual preceding air node and a finite conflict-release time.
    serial = 0
    deferred_hold_gates={}
    hold_family_services={};hold_branch_services={}
    maximum_repair_depth=sum(len(chain) for chain in components['robot_chains'].values())

    def family(entry):
        return entry[-1]['root_candidate_index']

    def branch(entry):
        repair=entry[-1]
        kind=(repair['advance_basis'] if repair.get('variant')=='advance_crossing_then_post_conflict_air_wait'
              else 'preceding_air_wait')
        # The two robots are distinct conflict-resolution alternatives. A
        # long clear prefix must not repeatedly choose one robot's hold nodes
        # while deleting the opposite precedence before it is evaluated.
        if repair.get('variant')=='exchange_future_wait_before_conflict':
            kind='exchange_future_wait_before_conflict'
        kind += ':'+repair['robot_id']+'->'+repair['conflicting_robot_id']
        return family(entry),kind

    def branch_rank(entry):
        if proposal_ranker is not None:
            risk=entry[-1].get('temporal_neural_ranking',{}).get('collision_risk_score',0.)
            return (branch_expansions.get(branch(entry),0)+hold_branch_services.get(branch(entry),0),
                    entry[2],risk,*entry[:2],*entry[3:5])
        return (branch_expansions.get(branch(entry),0),*entry[:5])

    def trim_frontier():
        # Keep 24 active slots. A not-yet-evaluated repair class may retain
        # one deferred representative per root; it is not a failed candidate.
        # This prevents identical prefix/Cmax/depth ties from discarding every
        # later-enqueued zero-start or whole-motion advance by serial alone.
        pool={entry[4]:entry for entry in [*frontier,*untried_representatives.values()]
              if schedule_signature(entry[5],entry[6]) not in seen and
              entry[2]<=allowed_cmax()+1e-9}
        ordered=sorted(pool.values(),key=branch_rank)
        representatives={}
        for entry in ordered:
            representatives.setdefault(family(entry),entry)
        retained=sorted(representatives.values(),key=lambda entry:(
            family_expansions[family(entry)],family(entry)))
        reserved_serials={entry[4] for entry in retained}
        retained.extend(entry for entry in ordered if entry[4] not in reserved_serials)
        frontier[:]=retained[:24]
        active_serials={entry[4] for entry in frontier}
        active_branches={branch(entry) for entry in frontier}
        untried_representatives.clear()
        for entry in ordered:
            key=branch(entry)
            if entry[4] not in active_serials and key not in active_branches and not branch_expansions.get(key,0):
                untried_representatives.setdefault(key,entry)
        queued.clear()
        queued.update(schedule_signature(entry[5],entry[6])
                      for entry in [*frontier,*untried_representatives.values()])
        live={entry[4]for entry in [*frontier,*untried_representatives.values()]}
        for key in list(deferred_hold_gates):
            if key not in live:deferred_hold_gates.pop(key)

    def enqueue(delays,air_waits,depth,repair,prefix_count=0,clear_until=0.,*,hold_gate=None):
        nonlocal serial
        key = schedule_signature(delays,air_waits)
        cmax = predicted_cmax(delays,air_waits)
        if key in seen or key in queued or depth>maximum_repair_depth:
            return
        if cmax>allowed_cmax()+1e-9:
            return
        queued.add(key);serial += 1
        family_expansions.setdefault(repair['root_candidate_index'],0)
        frontier.append((-prefix_count,-clear_until,cmax,-depth,serial,
                         deepcopy(delays),deepcopy(air_waits),repair))
        if hold_gate is not None:deferred_hold_gates[serial]=hold_gate
        if len(frontier)>24:
            trim_frontier()

    hold_budget_progress={}

    def repairs(trial,proposal,depth):
        result = trial['pair_result']
        if result['status']!='conflict':
            return
        # Generating a repair invokes rejection-only geometry for candidate
        # holds. With no evaluation slots left this queue cannot be executed.
        # Preserve the unresolved roots instead of spending post-budget queries.
        if len(trials)>=max_candidates:
            deferred_repair_roots_after_budget.append(trial['candidate_index'])
            return
        root_candidate_index=(trial.get('repair_source') or {}).get(
            'root_candidate_index',trial['candidate_index'])
        witness = result['witness'];clock=proposal['common_clock']
        events = clock['original_events'];at=witness['time_s']
        row_times=([row['time_s']for row in clock['rows']]
            if not clock.get('rejection_time_curves_only')else None)
        prefix_count = sum(e['event_code']=='TASK_COMPLETE' and e['time_s']<=at for e in events)

        def hold_conflicts(robot,peer,node,duration):
            # Waiting has spatial occupancy too. Reject a proposed hold as
            # soon as an actual peer pose intersects it, before constructing
            # another full schedule. This is rejection-only: a clear sparse
            # hold screen never replaces the final all-pair dense check.
            held=dict(q7=node['q7'],tool_symbol=node['tool_symbol'],glue_on=False,
                owner_id='proposed_hold:'+node['air_owner_id'],phase='hold',
                seam_id=node.get('seam_id'),operation_index=node.get('operation_index'))
            begin=node['time_s'];end=begin+duration;last=-float('inf')
            others=[peer,*[r for r in robots if r not in (robot,peer)]]
            rows=(clock['rows'][bisect_left(row_times,begin):]if row_times is not None else
                (row for block in original_coarse_blocks(clock,begin_s=begin,end_s=end+1e-9)for row in block))
            for row in rows:
                if row['time_s']>end+1e-9:break
                if row['time_s']-last<.1-1e-9:continue
                last=row['time_s']
                for other in others:
                    a,b=sorted((robot,other))
                    sa=held if a==robot else row['robots'][a]
                    sb=held if b==robot else row['robots'][b]
                    answer=oracle(a,sa,b,sb)
                    hold_budget_progress['completed_pair_records']+=1
                    hold_budget_progress.update(last_checked_time_s=row['time_s'],last_robot_pair=[a,b])
                    if on_record:
                        on_record(dict(candidate_index=trial['candidate_index'],
                            clock_sha256=clock['clock_sha256'],checking_phase='proposed_hold_rejection',
                            time_s=row['time_s'],robot_a=a,robot_b=b,state_a=sa,state_b=sb,answer=answer,
                            hold_start_s=begin,hold_end_s=end))
                    if answer['status']=='conflict':
                        hold_rejections.append(dict(parent_candidate_index=trial['candidate_index'],
                            robot_id=robot,other_robot_id=other,air_owner_id=node['air_owner_id'],
                            air_source_node_index=node['air_source_node_index'],
                            hold_start_s=begin,hold_end_s=end,conflict_time_s=row['time_s'],
                            lower_bound_m=answer['lower_bound_m']))
                        return True
            return False
        for side,other_side in (('a','b'),('b','a')):
            robot,other = witness['robot_'+side],witness['robot_'+other_side]
            state,other_state = witness['state_'+side],witness['state_'+other_side]
            owner,other_owner = state['owner_id'],other_state['owner_id']
            own_events = [e for e in events if e['robot_id']==robot]
            other_events = [e for e in events if e['robot_id']==other]
            other_end=max((e['time_s'] for e in other_events if
                           e['owner_id']==other_owner),default=at+.1)
            releases={other_end}
            # A closed gun at a seam endpoint still occupies that workspace.
            next_air_end=min((e['time_s'] for e in events if e['robot_id']==other and
                e['event_code']=='AIR_MOVE_END' and e['time_s']>other_end+1e-9),default=None)
            if next_air_end is not None:
                releases.add(next_air_end)

            # Advance the crossing, then repay that advance after the conflict
            # at an original gun-off node before this robot's selected task.
            # A wait before the conflict would cancel the advance there too.
            alignment=trial.get('target_processing_alignment') or {}
            target_seed=processing_target(trial.get('repair_source'))
            delay_ticks=signature(trial['start_delays_s'])[robots.index(robot)]
            if alignment.get('relative_start_times_preserved') is True and target_seed and delay_ticks>0:
                target_start=next((e for e in own_events if e['event_code']=='DISPENSE_START' and
                    e['seam_id']==target_seed['tasks'][robot] and
                    e['owner_id']==target_seed['starts'][robot]['owner_id']),None)
                after=[] if target_start is None else [e for e in own_events if
                    e['event_code']=='PATH_SAMPLE' and 'air_source_node_index' in e and
                    not e['glue_on'] and e['time_s']>at+1e-9 and
                    (e['time_s'],e['sequence'])<(target_start['time_s'],target_start['sequence'])]
                # Prefer the end of the current/next actual air motion, then
                # the last gun-off node before the target. An immediately
                # adjacent crossing node often remains in the narrow region.
                ends=[] if target_start is None else [e for e in own_events if
                    e['event_code']=='AIR_MOVE_END' and e['time_s']>at+1e-9 and
                    (e['time_s'],e['sequence'])<(target_start['time_s'],target_start['sequence'])]
                first_end_nodes=[e for e in after if ends and e['air_owner_id']==ends[0]['owner_id'] and
                    (e['time_s'],e['sequence'])<(ends[0]['time_s'],ends[0]['sequence'])]
                choices=([first_end_nodes[-1]] if first_end_nodes else [])+([after[-1]] if after else [])
                post_nodes={(e['air_owner_id'],e['air_source_node_index']):e for e in choices}

                # Moving forward uses own exit minus the peer's entry, not
                # the peer's exit minus the current time (a backward delay).
                own_after=next((e for e in own_events if e['time_s']>at),None)
                peer_before=[e for e in other_events if e['time_s']<=at]
                intervals=[]
                if own_after is not None and peer_before:
                    intervals.append(('original_conflict_segment',own_after['time_s'],peer_before[-1]['time_s']))
                own_owner=[e for e in own_events if e['owner_id']==owner]
                peer_owner=[e for e in other_events if e['owner_id']==other_owner]
                if own_owner and peer_owner:
                    intervals.append(('current_motion_or_wait',max(e['time_s'] for e in own_owner),
                                      min(e['time_s'] for e in peer_owner)))
                advances={}
                for basis,own_end,other_start in intervals:
                    ticks=max(1,ceil((own_end-other_start+quantum-1e-10)/quantum))
                    if ticks<=delay_ticks:
                        advances.setdefault(ticks,dict(advance_basis=basis,
                            own_conflict_interval_end_s=own_end,other_conflict_interval_start_s=other_start))
                # Earliest permitted start is a physical boundary, not a
                # random offset. Repay all initial waiting after the crossing.
                advances.setdefault(delay_ticks,dict(advance_basis='zero_initial_delay_boundary'))
                for ticks,basis in sorted(advances.items()):
                    amount=round(ticks*quantum,9)
                    for (air_owner,index),node in post_nodes.items():
                        # Copy the parent waits, never a normal repair's newly
                        # inserted pre-conflict wait or relocated wait.
                        changed=deepcopy(trial.get('air_node_waits_s',{}))
                        node_waits=changed.setdefault(robot,{}).setdefault(air_owner,{})
                        node_waits[str(index)]=node_waits.get(str(index),0.)+amount
                        delays=dict(trial['start_delays_s'])
                        delays[robot]=round((delay_ticks-ticks)*quantum,9)
                        repair=dict(parent_candidate_index=trial['candidate_index'],
                            root_candidate_index=root_candidate_index,robot_id=robot,
                            conflicting_robot_id=other,air_owner_id=air_owner,air_source_node_index=index,
                            source_node_time_s=node['time_s'],added_wait_s=amount,advance_s=amount,
                            initial_delay_before_s=trial['start_delays_s'][robot],
                            initial_delay_after_s=delays[robot],witness_time_s=at,
                            other_occupancy_release_s=other_end,target_task_ids=target_seed['tasks'],
                            target_start_before_s=target_start['time_s'],
                            parent_target_common_shift_s=alignment.get('common_shift_s'),
                            variant='advance_crossing_then_post_conflict_air_wait',
                            waiting_node_safety='candidate_requires_full_pair_check',**basis)
                        enqueue(delays,changed,depth+1,repair,prefix_count,at)
            if str(owner).startswith('@initial:') or str(other_owner).startswith('@terminal:'):
                continue
            blocked_wait = next((e for e in own_events if e['owner_id']==owner and
                                e['event_code']=='WAIT_START' and 'air_source_node_index' in e),None)
            limit = blocked_wait['time_s'] if blocked_wait else at-1e-9
            nodes = [e for e in own_events if e['event_code']=='PATH_SAMPLE' and
                     'air_source_node_index' in e and e['time_s']<=limit]
            if blocked_wait:
                nodes = [e for e in nodes if (e['air_owner_id'],e['air_source_node_index'])!=
                         (blocked_wait['air_owner_id'],blocked_wait['air_source_node_index'])]
                wait_feedback.append(dict(candidate_index=trial['candidate_index'],robot_id=robot,
                    pair=[witness['robot_a'],witness['robot_b']],time_s=at,
                    hold_location='original_air_node',air_owner_id=blocked_wait['air_owner_id'],
                    air_source_node_index=blocked_wait['air_source_node_index'],
                    action='relocate_wait_to_earlier_original_air_node',
                    fixed_route_infeasibility_proven=False))
            if not nodes:
                continue
            if not blocked_wait:
                from temporal_wait_exchange import probe_local_release
                from process_overlap_seeds import OriginalTimeline
                timeline=OriginalTimeline(events,robots)
                def probe_record(t,a,sa,b,sb,answer):
                    hold_budget_progress['completed_pair_records']+=1
                    hold_budget_progress.update(last_checked_time_s=t,last_robot_pair=[a,b])
                    if on_record:on_record(dict(candidate_index=trial['candidate_index'],
                        clock_sha256=clock['clock_sha256'],checking_phase='temporal_release_probe',
                        counterfactual_probe=True,frozen_robot_id=robot,frozen_robot_time_s=at,
                        time_s=t,robot_a=a,robot_b=b,state_a=sa,state_b=sb,answer=answer))
                release=probe_local_release(witness,robot,other,
                    lambda r,t:timeline.state(r,t,{}),oracle,end_s=other_end,
                    quantum_s=quantum,on_probe=probe_record)
                if release is not None:
                    releases.add(release['observed_clear_time_s'])
                    local_release_records.append(dict(parent_candidate_index=trial['candidate_index'],**release))
            # Last original air node plus progressively earlier alternatives;
            # include the start of that air path to reach an outside position.
            choices=[]
            for back in (0.,.1,.5,1.):
                eligible=[e for e in nodes if e['time_s']<=nodes[-1]['time_s']-back+1e-10]
                if eligible:choices.append(eligible[-1])
            same_path=[e for e in nodes if e['air_owner_id']==nodes[-1]['air_owner_id']]
            if same_path:choices.append(same_path[0])
            unique={(e['air_owner_id'],e['air_source_node_index']):e for e in choices}
            for (air_owner,index),node in unique.items():
                waits=deepcopy(trial.get('air_node_waits_s',{}))
                moved=0.
                if blocked_wait:
                    source_owner=blocked_wait['air_owner_id'];source_index=str(blocked_wait['air_source_node_index'])
                    moved=waits.get(robot,{}).get(source_owner,{}).pop(source_index,0.)
                # Moving an obstructing hold earlier preserves its duration;
                # do not merely lengthen the same blocked hold over and over.
                amounts=[moved] if blocked_wait else [max(quantum,release-reference+quantum)
                    for release in releases for reference in (at,node['time_s'])]
                for amount in set(ceil((v-1e-10)/quantum)*quantum for v in amounts if v>0):
                    changed=deepcopy(waits)
                    target=changed.setdefault(robot,{}).setdefault(air_owner,{})
                    target[str(index)]=target.get(str(index),0.)+amount
                    if proposal_ranker is None and hold_conflicts(robot,other,node,target[str(index)]):
                        continue
                    repair=dict(parent_candidate_index=trial['candidate_index'],
                        root_candidate_index=root_candidate_index,robot_id=robot,
                        conflicting_robot_id=other,air_owner_id=air_owner,air_source_node_index=index,
                        source_node_time_s=node['time_s'],added_wait_s=amount,
                        relocated_blocked_wait=bool(blocked_wait),
                        witness_time_s=at,other_occupancy_release_s=other_end,
                        waiting_node_safety='candidate_requires_full_pair_check')
                    target_seed=processing_target(trial.get('repair_source'))
                    target_start=None if target_seed is None else next((e for e in own_events if
                        e['event_code']=='DISPENSE_START' and e['seam_id']==target_seed['tasks'][robot]
                        and e['owner_id']==target_seed['starts'][robot]['owner_id']),None)
                    if not blocked_wait and target_start is not None and target_start['time_s']>at:
                        from temporal_wait_exchange import exchange_future_wait
                        credit=exchange_future_wait(events,waits,robot,after_s=at,
                            before_s=target_start['time_s'],amount_s=amount)
                        if credit is not None:
                            moved_waits=credit['air_node_waits_s']
                            dest=moved_waits.setdefault(robot,{}).setdefault(air_owner,{})
                            dest[str(index)]=dest.get(str(index),0.)+amount
                            exchange=dict(repair,variant='exchange_future_wait_before_conflict',
                                borrowed_future_wait_nodes=credit['source_nodes'],
                                target_task_ids=target_seed['tasks'],
                                target_start_before_s=target_start['time_s'],
                                total_wait_preserved=True)
                            enqueue(trial['start_delays_s'],moved_waits,depth+1,exchange,prefix_count,at,
                                hold_gate=lambda robot=robot,other=other,node=node,duration=dest[str(index)]:
                                    hold_conflicts(robot,other,node,duration))
                    if proposal_ranker is not None:
                        repair['hold_rejection_order']='after_learned_frontier_selection'
                    enqueue(trial['start_delays_s'],changed,depth+1,repair,prefix_count,at,
                        hold_gate=(lambda robot=robot,other=other,node=node,duration=target[str(index)]:
                            hold_conflicts(robot,other,node,duration))if proposal_ranker is not None else None)

    def repairs_with_query_budget(trial,proposal,depth):
        nonlocal query_budget_exhausted,unfinished_candidate
        hold_budget_progress.clear()
        hold_budget_progress.update(completed_pair_records=0,last_checked_time_s=None,last_robot_pair=None)
        try:
            repairs(trial,proposal,depth)
        except PairQueryBudgetPending as exc:
            query_budget_exhausted=True
            unfinished_candidate=dict(status='query_budget_pending',phase='hold_screen',
                parent_candidate_index=trial['candidate_index'],all_pairs_checked=False,
                budget_reason=str(exc),**hold_budget_progress)

    seed_runs=list(hint_runs)
    if baseline_trial is not None:
        seed_runs.append((baseline_trial,initial))
    # Evaluate compressed incumbents before pruning the repair frontier.
    # Otherwise their still-unknown clear prefixes lose to tiny repairs of the
    # zero-delay start, even when an incumbent prefix covers many more tasks.
    if selected is not None and repair_seed is None:
        current=signature(selected['start_delays_s'])
        seed_waits=deepcopy(selected.get('air_node_waits_s',{}))
        seed_ticks=set()
        for numerator in (1,2,3):
            seed_ticks.add(tuple(t*numerator//4 for t in current))
        for i,ticks in enumerate(current):
            if ticks:
                for numerator in (2,3):
                    changed=list(current);changed[i]=ticks*numerator//4
                    seed_ticks.add(tuple(changed))
        for ticks in sorted(seed_ticks,key=lambda value:predicted_cmax(normalized(value),seed_waits)):
            if optimization_finished():break
            trial=evaluate(normalized(ticks),'screen_compressed_incumbent',air_waits=seed_waits)
            if trial is not None:
                seed_runs.append((trial,last_proposal))
    # A compressed clock with insufficient common dispensing is a timing
    # repair opportunity, not geometric infeasibility. Keep its early releases
    # and align a processing window at actual gun-off nodes before discarding
    # the branch. Any resulting collision enters the same learned frontier.
    if minimum_overlap>0 and isfinite(allowed_cmax())and not optimization_finished():
        rejected=[(t,p)for t,p in seed_runs if t['pair_result']['status']=='required_processing_overlap_not_met']
        if rejected and len(trials)<max_candidates:
            source_trial,source_proposal=min(rejected,key=lambda row:(row[0]['Cmax_s'],row[0]['candidate_index']))
            from sdk_slack_overlap import propose_local_processing_alignment
            seed_execution=dict(native_request=initial['native_request'],
                common_clock=source_proposal['common_clock'],start_delays_s=source_trial['start_delays_s'],
                air_node_waits_s=source_trial['air_node_waits_s'])
            alignment_seeds=propose_local_processing_alignment(seed_execution,completion_bound_s=allowed_cmax(),
                minimum_overlap_s=minimum_overlap,maximum_seeds=2)
            for seed in alignment_seeds:
                if optimization_finished()or len(trials)>=max_candidates:break
                starts={r:dict(owner_id=v['mode_id'])for r,v in seed['selected_tasks'].items()}
                target=dict(tasks={r:v['task_id']for r,v in seed['selected_tasks'].items()},starts=starts,
                    seed_process_start_s={r:v['process_start_s']for r,v in seed['local_wait_boundaries'].items()})
                meta=dict(type='local_processing_reservation',numeric_source_candidate_index=source_trial['candidate_index'],
                    local_wait_boundaries=seed['local_wait_boundaries'],local_processing_target=target,
                    inherited_acceptance=False)
                trial=evaluate(seed['start_delays_s'],'local_processing_alignment',
                    air_waits=seed['air_node_waits_s'],repair=meta)
                if trial is not None:
                    seed_runs.append((trial,last_proposal))
                    local_processing_repair_records.append(dict(source_candidate_index=source_trial['candidate_index'],
                        candidate_index=trial['candidate_index'],selected_tasks=seed['selected_tasks'],
                        predicted_Cmax_s=seed['predicted_Cmax_s'],actual_Cmax_s=trial['Cmax_s'],
                        predicted_all_robot_processing_s=seed['predicted_all_robot_processing_s'],
                        actual_all_robot_processing_s=trial['processing_overlap']['all_robots_processing_s'],
                        geometry_status=trial['pair_result']['status']))
    for trial,proposal in seed_runs:
        if optimization_finished():break
        repairs_with_query_budget(trial,proposal,0)
    # Without a feasible clock there is no improvement phase to reserve for.
    # Spend the finite budget on repair rather than returning with unused slots.
    # Reserve part of the same budget for refining actual conflict releases.
    reserve=20 if selected and critical_release(trials,selected,base_completion,quantum) else 12
    local_limit=(max_candidates if selected is None else
        max(len(trials),max_candidates-min(reserve,max(0,(max_candidates-len(trials))//4))))
    while (frontier or untried_representatives) and len(trials)<local_limit and not optimization_finished():
        if untried_representatives:
            trim_frontier()
        if not frontier:
            break
        if proposal_ranker is not None:
            # Rank the bounded numeric frontier, not every discarded raw
            # proposal. Geometry work follows the learned selection below.
            for entry in frontier:
                if optimization_finished():break
                repair=entry[-1]
                if 'temporal_neural_ranking'in repair:continue
                parent=trials[repair['parent_candidate_index']]
                ranked=dict(start_delays_s=entry[5],air_node_waits_s=entry[6],repair_source=dict(
                    yielding_robot=repair['robot_id'],reserved_robot=repair['conflicting_robot_id'],
                    added_wait_s=repair['added_wait_s'],
                    actual_counterexample=parent['pair_result']['witness']))
                ranking=proposal_ranker(components,parent,ranked)
                risk=ranking['collision_risk_score']
                if not isfinite(risk)or not 0.<=risk<=1.:raise ValueError('Invalid temporal neural risk score')
                repair.update(temporal_neural_ranking=ranking,
                    temporal_ranking_source_clock_sha256=parent['clock_sha256'])
            if optimization_finished():break
        # Round-robin by actual expansion count across seed families; retain
        # repair-class diversity before clear-prefix priority within a family.
        def family_rank(root):
            best=min((entry[2],entry[-1].get('temporal_neural_ranking',{}).get('collision_risk_score',0.))
                for entry in frontier if family(entry)==root)
            return (family_expansions[root]+hold_family_services.get(root,0),*best,root)
        next_family=min({family(entry) for entry in frontier},key=family_rank)
        position=min((i for i,entry in enumerate(frontier) if family(entry)==next_family),
                     key=lambda i:branch_rank(frontier[i]))
        branch_key=branch(frontier[position])
        _,_,_,negative_depth,entry_serial,delays,air_waits,repair=frontier.pop(position)
        hold_gate=deferred_hold_gates.pop(entry_serial,None)
        queued.discard(schedule_signature(delays,air_waits))
        if predicted_cmax(delays,air_waits)>allowed_cmax()+1e-9:
            continue
        if hold_gate is not None:
            hold_budget_progress.clear()
            hold_budget_progress.update(completed_pair_records=0,last_checked_time_s=None,last_robot_pair=None)
            try:
                rejected=hold_gate()
            except PairQueryBudgetPending as exc:
                query_budget_exhausted=True
                unfinished_candidate=dict(status='query_budget_pending',phase='ranked_hold_screen',
                    parent_candidate_index=repair['parent_candidate_index'],all_pairs_checked=False,
                    budget_reason=str(exc),**hold_budget_progress)
                break
            if rejected:
                hold_family_services[next_family]=hold_family_services.get(next_family,0)+1
                hold_branch_services[branch_key]=hold_branch_services.get(branch_key,0)+1
                continue
        repair=dict(repair,family_expansion_count_before=family_expansions[next_family],
            repair_branch_class=branch_key[1],
            branch_expansion_count_before=branch_expansions.get(branch_key,0))
        trial=evaluate(delays,'local_air_node_coordination',air_waits=air_waits,repair=repair)
        if trial is not None:
            family_expansions[next_family]+=1
            branch_expansions[branch_key]=branch_expansions.get(branch_key,0)+1
            repairs_with_query_budget(trial,last_proposal,-negative_depth)

    # Finally try a bounded set of substantial wait reductions.  Failure of a
    # particular offset does not rule out any earlier offset (nonmonotone).
    reduce_waits()

    # A failed interpolation never excludes a whole interval. Only the
    # sampled pair oracle may admit a newly generated common clock.
    for _ in range(min(8,max_candidates-len(trials))):
        if selected is None or optimization_finished():break
        release=critical_release(trials,selected,base_completion,quantum)
        if not release:break
        trial=evaluate(release.pop('delays'),'witness_relative_release',repair=release)
        if trial is None:break

    if selected and not optimization_finished() and len(trials)<max_candidates:
        for shift in align_release_slack(selected,base_completion,quantum):
            if len(trials)>=max_candidates or optimization_finished():break
            evaluate(shift.pop('delays'),'align_release_slack',repair=shift)

    return finish_schedule()


