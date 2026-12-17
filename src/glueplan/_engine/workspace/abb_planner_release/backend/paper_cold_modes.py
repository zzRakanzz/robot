from air_entry_path import V1_POLICY,V2_POLICY,entry_path_targets
"""Desktop adapter for the actual entry-follow, dense-check and short-link loop."""
from contextlib import nullcontext
from hashlib import sha256
from math import isfinite
from pathlib import Path
from source_contract import input_backend
from types import SimpleNamespace
from uuid import uuid4
from time import perf_counter
import json
from static_body_self_equivalence import qualified_auxiliary_paths


import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt, map_coordinates

def path_obstacles(body,points,extent=.78,pitch=.012):
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    knots=np.unique(np.r_[length,np.linspace(0,length[-1],min(17,2+int(length[-1]/.025)))])
    ps=np.stack([np.interp(knots,length,axis) for axis in points.T],axis=1)
    origin=ps[0]
    X0,X1=ps.min(0)-extent,ps.max(0)+extent
    n=int(np.ceil(extent/pitch))
    field=np.ones([2*n+1]*3,bool)
    # Deduplicate occupied cells per body bucket before merging. A scalar
    # cell index preserves the original nearest-cell rule without sorting xyz rows.
    start=np.floor((X0-origin)/pitch).astype(np.int64)
    dims=tuple(np.ceil((X1-origin)/pitch).astype(np.int64)-start+1)
    cells=[]
    for b in body.vehicle:
        if np.any(b.lo>X1) or np.any(b.hi<X0):continue
        triangles=b.vertices[b.faces[b.face_ids]]
        for v in (triangles.reshape(-1,3),triangles.mean(axis=1)):
            v=v[((v>=X0)&(v<=X1)).all(1)]
            if not len(v):continue
            coord=np.rint((v-origin)/pitch).astype(np.int64)-start
            cells.append(np.unique(np.ravel_multi_index(coord.T,dims)))
    if cells:
        vox=np.stack(np.unravel_index(np.unique(np.concatenate(cells)),dims),axis=1)+start
        for offset in np.unique(np.rint((ps-origin)/pitch).astype(np.int64),axis=0):
            inds=vox-offset
            hit=inds[(np.abs(inds)<=n).all(1)]+n
            field[tuple(hit.T)]=False
    return distance_transform_edt(field)*pitch,pitch,n

def surface_points(part):
    verts,tris=part.mesh
    # Keep points on broad faces as well as thin tubes.
    V=np.vstack((verts,verts[tris].mean(axis=1)))
    _,i=np.unique(np.rint(V/.021).astype(np.int32),axis=0,return_index=True)
    return V[i]

def clearance_directions(field,V,arm,ref):
    vals,pitch,n=field
    tcp=arm.physical_tip+arm.spray_axis*arm.virtual_extension_m
    local=V-tcp
    def cost(angles):
        rotations=Rotation.from_rotvec(angles).as_matrix()@ref
        coord=local@rotations.transpose(0,2,1)
        dist=map_coordinates(vals,(coord/pitch+n).transpose(2,0,1),order=1,mode='nearest')
        return np.mean(np.maximum(0,1.-dist/.033)**2,axis=1)+.0004*np.sum(angles**2,axis=1)
    # Each round retains previous solution and explores gradient directions at decreasing scale.
    nodes=np.zeros((1,3))
    search=np.array([[i,j,k]for i in [-1,0,1]for j in [-1,0,1]for k in [-1,0,1]])
    seen=[]
    for step in np.radians([36,24,16,10,6,3]):
        angles=(nodes[:,None,:]+step*search[None,:,:]).reshape(-1,3)
        score=cost(angles)
        if not seen: init=score[len(search)//2]
        kept=[]
        for ix in np.argsort(score):
            if all(np.linalg.norm(b-angles[ix])>max(step*.99,.28) for b in kept):
                kept.append(angles[ix]); seen.append((float(score[ix]),angles[ix]))
                if len(kept)==5:break
        nodes=np.array(kept)
    return init, sorted(seen,key=lambda x:x[0])[:4]

from scipy.optimize import least_squares

def recover_tool_pose(arm,q,target,R,*,wrist=False):
    lo,hi=np.vstack((arm.rail_bounds,arm.limits_rad)).T
    tcp=arm.physical_tip+arm.virtual_extension_m*arm.spray_axis
    rotation_weight=.022 if wrist else .08
    def objective(x):
        T=arm.tool(x)
        residual=np.r_[T[:3,3]+T[:3,:3]@tcp-target,
                       rotation_weight*Rotation.from_matrix(T[:3,:3]@R.T).as_rotvec(),.003*(x-q)]
        # Preserve shoulder and elbow near the observed clear posture. Orientation
        # is a soft search preference; the physical outlet target stays fixed.
        return np.r_[residual,.045*(x[2:4]-q[2:4])] if wrist else residual
    # Avoid a vanishing trust region when the neutral pose is on a bound.
    # Keep the actual predecessor as the regularization target.
    pad=np.minimum(.001,(hi-lo)/4)
    start=np.clip(q,lo+pad,hi-pad)
    result=least_squares(objective,start,bounds=(lo,hi),max_nfev=30 if wrist else 22)
    return result.x, float(np.linalg.norm(result.fun[:3])),float(np.linalg.norm(result.fun[3:6])/rotation_weight)

def guide_tool(geometry,points,task_id,templates,hints,ports,limit,deadline,*,wrist=False,local_distances=None):
    """Suggest an IK start using the swept nozzle field. No motion is admitted here."""
    log=[]
    points=np.asarray(points,float)
    if not hints or limit<=0 or perf_counter()>=deadline:return log
    geometry.ensure_body()
    tool=geometry.full_geometry.parts[-1]
    cloud=surface_points(tool)
    field=path_obstacles(geometry.full_geometry,points)
    for robot,options in hints.items():
        axis,norm,bounds,items=templates[robot]
        for port in ports:
            if len(log)>=limit or perf_counter()>=deadline:return log
            arm=geometry.arm(robot,port)
            # All outlets belong to one physical tool. Recompute the virtual
            # point with the alternative outlet before projecting the rail.
            adjusted=[]
            for mode,j,q,_,flip in items:
                if mode['task_id']==task_id: continue
                adjusted.append((dict(mode,tool_symbol=port),j,q,arm.process_point(q)[0],flip))
            if not adjusted:continue
            ref=project_templates((axis,norm,bounds,adjusted),points,task_id)[port]
            if local_distances is not None:
                distance=local_distances[robot]
                if not nearer_projection(ref,distance):continue
                ref.update(local_anchor_distance_m=distance,local_transfer=True)
            q=np.asarray(ref['q7'])
            R=arm.tool(q)[:3,:3]
            init,changes=clearance_directions(field,cloud,arm,R)
            if not wrist and local_distances is None and init<.01:continue
            near=-1 if ref['entry_source_u'] else 0
            far=-1-near
            def observe(idx,initial,R_goal):
                if len(log)>=limit or perf_counter()>=deadline:return None
                new,err,angle=recover_tool_pose(arm,initial,points[idx],R_goal,wrist=wrist)
                if err>.0015 or perf_counter()>=deadline:return None
                result=geometry.check_static(robot,port,new.tolist())
                log.append(dict(robot_id=robot,tool_symbol=port,orientation_change_rad=rv.tolist(),
                    source_u=float(idx!=0),rail_m=float(new[0]),wrist_priority=wrist,
                    occupancy_loss_before=float(init),regularized_loss_after=float(score),
                    position_error_m=err,rotation_fit_error_rad=angle,valid=result['valid'],
                    body_scenarios=result['body_scenarios'],self_pair=result.get('limiting_self_parts')))
                if result['valid']:return new,err
            first=None
            seen=[]
            candidates=[*changes,(init,np.zeros(3))] if wrist else changes
            if local_distances is not None:
                candidates=[(init,np.zeros(3))]+[(s,v)for s,v in changes if s<init]
            for score,rv in candidates:
                if (not wrist and local_distances is None and score>=init) or len(log)>=limit or perf_counter()>=deadline:break
                if any(np.linalg.norm(rv-previous)<(.05 if wrist else 1e-9)for previous in seen):continue
                seen.append(rv)
                R_goal=Rotation.from_rotvec(rv).as_matrix()@R
                start=observe(near,q,R_goal)
                if start is None:continue
                if first is None:first=(*start,near,rv,False)
                end=observe(far,start[0],R_goal)
                if end is not None:
                    first=(*start,near,rv,True)
                    break
                # Constrain the difficult endpoint first. The correction is
                # a rail displacement, never a change of the process points.
                correction=((points[far]-points[near])@axis/norm)
                shifted=start[0].copy()
                shifted[0]=np.clip(shifted[0]+correction,*bounds)
                if abs(shifted[0]-start[0][0])<1e-6:continue
                other=observe(far,shifted,R_goal)
                if other is not None and observe(near,other[0],R_goal) is not None:
                    first=(*other,far,rv,True)
                    break
            if first is not None:
                new,err,k,angle,paired=first
                ref.update(q7=new.tolist(),predicted_error_m=err,clearance_guided=True,
                           entry_source_u=float(k!=0),both_endpoints_checked=paired,
                           before_correction_m=ref['predicted_error_m'],rotation_adjustment_rad=angle.tolist())
                options[port]=ref
    return log


def nearer_projection(proposal,distance):
    return np.isfinite(distance) and 2*proposal['predicted_error_m']<distance


def relative_templates(modes, targets, robots, arm_for, center_y, *, reorient=(), local_retry=False):
    """Transfer arm postures, or reuse a receiver's endpoints for tool reorientation."""
    import numpy as np
    hints={}
    for target in targets:
        rid=target['robot_id']
        robot=robots[rid]
        base=np.asarray(robot['world_from_base_zero_m'])
        axis=np.asarray(robot['e1_world_displacement_per_m'],float)
        axis_sq=float(axis @ axis)
        same_arm=rid in reorient
        connected=any(m['robot_id']==rid and m.get('initial_component_connection_available') for m in modes)
        if axis_sq<1.e-12 or (not same_arm and connected!=local_retry):
            continue
        templates=[]
        for mode in modes:
            src=mode['robot_id']
            if ((src==rid)!=same_arm or src not in robots or
                    not mode.get('body_self_verified') or not mode.get('whole_process_reachable')):
                continue
            tool=mode['tool_symbol']
            arm=arm_for(rid,tool)
            if same_arm:
                for j in (0,-1):
                    q=np.asarray(mode['process']['q7'][j],float)
                    templates.append((mode,j,q,arm.process_point(q)[0],False))
                continue
            prev=arm_for(src,tool)
            if not (np.array_equal(arm.axes,prev.axes) and np.allclose(arm.pivots,prev.pivots)):
                continue
            source_base=np.asarray(robots[src]['world_from_base_zero_m'])
            reflect=(source_base[1,3]-center_y)*(base[1,3]-center_y)<0.
            signs=np.ones(len(arm.axes))
            if reflect:
                # Revolute directions transform as axial vectors under reflection.
                rotation=base[:3,:3].T @ np.diag([1.,-1.,1.]) @ source_base[:3,:3]
                mirrored=-np.asarray(prev.axes) @ rotation.T
                signs=np.sign((arm.axes*mirrored).sum(axis=1))
                if not np.allclose(mirrored,arm.axes*signs[:,None]):continue
            for j in (0,-1):
                q=np.array(mode['process']['q7'][j],float)
                q[1:]*=signs
                if np.any(q[1:]<arm.limits_rad[:,0]) or np.any(q[1:]>arm.limits_rad[:,1]):continue
                q[0]=robot['initial_q7'][0]
                tip=arm.process_point(q)[0]
                templates.append((mode,j,q,tip,reflect))
        if templates:hints[rid]=(axis,axis_sq,robot['fixed_rail_interval_m'],templates)
    return hints


def project_templates(template,points,task_id):
    """Project onto the receiver's rail only. Residual ranks probes, not feasibility."""
    import numpy as np
    axis,axis_sq,bounds,items=template
    xyz=np.asarray(points,dtype=float)
    best={}
    for mode,j,q,tip,reflect in items:
        if mode['task_id']==task_id:continue
        tool=mode['tool_symbol']
        for k in (0,-1):
            rail=float(np.clip(q[0]+(xyz[k]-tip)@axis/axis_sq,*bounds))
            residual=float(np.linalg.norm(xyz[k]-tip-axis*(rail-q[0])))
            score=residual,abs(rail-q[0])
            if tool in best and score>=best[tool][0]:continue
            best[tool]=(score,dict(source_robot_id=mode['robot_id'],source_mode_id=mode['mode_id'],
                source_endpoint=j,tool_symbol=tool,reflected=bool(reflect),
                q7=[rail,*q[1:].tolist()],entry_source_u=float(k!=0),
                predicted_error_m=residual,geometry_inherited=False))
    return {tool:data[1] for tool,data in best.items()}


def relative_start_seeds(modes,targets,robots,points,task_id,arm_for,center_y):
    hints={}
    for rid,template in relative_templates(modes,targets,robots,arm_for,center_y).items():
        projected=project_templates(template,points,task_id)
        if projected:hints[rid]=projected
    return hints





def _read(path):return json.loads(Path(path).read_text('utf-8'))
def _save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False),'utf-8');temp.replace(path)


def provider_path(station):return station.results_dir/'paper_mode_feedback/provider.json'


def allocation_mode(mode):
    """Keep detailed IK search traces at their original per-route evidence file."""
    metadata=mode.get('generation_metadata')or{}
    trace_fields=('point_predecessor_qp_actions','point_predecessor_qp_action',
                  'point_predecessor_action_not_reused','local_redundancy_repairs')
    if not any(k in metadata for k in trace_fields):return mode
    source=(mode.get('static_component')or{}).get('source_result_file')
    if not source or Path(source).name!='process_modes.json' or not Path(source).is_file():return mode
    # _pool gives this route a new scene-specific mode_id. Preserve the original
    # identifier for looking up the search decisions, even after reassignment.
    summary={k:v for k,v in metadata.items()if k not in trace_fields}
    summary['search_trace_mode_id']=mode['mode_id']
    return dict(mode,generation_metadata=summary)


def follow_frontier(previous, records, counts, partials=None):
    """Keep the scheduling hint separate from same-run, unverified knots."""
    from generate_remaining_process_modes import interrupted_follow_span
    frontier=dict(previous)
    for record in records:
        task=record['task_id']
        for attempt in record['attempts']:
            failure=attempt.get('failure') or {}
            if partials is not None and failure.get('reason')=='interpolated_position':
                # The knots can be useful even though their connecting edges
                # failed. Preserve one proposal per arm/outlet for refinement.
                raw=attempt.get('point_proposal') or {}
                u=raw.get('source_u') or []
                error=failure.get('original_error_m')
                if (raw.get('geometry_checked_nodes_only') is True
                        and raw.get('original_process_order_preserved') is True
                        and len(u)==len(raw.get('q7') or []) and len(u)>=2
                        and u[0]==0 and u[-1]==1 and all(a<b for a,b in zip(u,u[1:]))
                        and error is not None and 0<error<float('inf')):
                    r,t=attempt['robot_id'],attempt['tool_symbol']
                    pool=partials.setdefault(task,{})
                    key=f'edge/{r}/{t}'
                    if error<pool.get(key,{}).get('edge_error_m',float('inf')):
                        pool[key]=dict(robot=r,tool=t,source_u=u,q7=raw['q7'],
                                       span=1.,edge_error_m=error)
            span=interrupted_follow_span(attempt,minimum=.5)
            if partials is not None and span>0:
                raw=attempt['failure']['partial_point_follow']
                # Track one best trace per endpoint pattern. A shorter trace
                # may already traverse a bottleneck missed by the longest.
                u=raw['source_u']
                key=('start' if u[0]==0 else '')+('end' if u[-1]==1 else '') or 'interior'
                pool=partials.setdefault(task,{})
                if span>pool.get(key,{}).get('span',0.)+1e-9:
                    pool[key]=dict(robot=attempt['robot_id'],tool=attempt['tool_symbol'],
                                   source_u=u,q7=raw['q7'],span=span)
            # Shorter fragments can seed a repair without moving this task
            # ahead of others in the main search.
            if span<2/3 or span<=frontier.get(task,{}).get('source_span',0.)+1e-9:continue
            frontier[task]=dict(task=task,prior_pass=counts[task],source_span=span,
                robot_id=attempt['robot_id'],tool_symbol=attempt['tool_symbol'],
                point_count=len(attempt['failure']['partial_point_follow']['q7']))
    return frontier


def user_provider(station):
    """Load only this user's unchanged scene/reference/rail feedback."""
    path=provider_path(station)
    if not path.exists():return {}
    provider=_read(path);profile=station.scenario.profile.to_dict()
    if provider.get('profile_id')!=profile['profile_id']:return {}
    from route_reuse_components import physical_components,task_reference
    physical=getattr(station,'paper_physical_components',None) or physical_components(station.root)
    frames={r:dict(world_from_base_zero_m=v['world_from_base_zero_m'],
        e1_world_displacement_per_m=v['e1_world_displacement_per_m'])for r,v in profile['robots'].items()}
    if provider.get('physical_components')!=physical or provider.get('base_frames')!=frames:return {}
    if 'modes'in provider:provider['modes']=[allocation_mode(m)for m in provider['modes']]
    references=provider.get('source_task_references',{})
    current_references={task:reference for task,reference in references.items()
        if task in station.seams and task_reference(station.seams[task])==reference}
    if current_references==references:return provider
    provider=dict(provider,source_task_references=current_references,
        partial_knots={t:v for t,v in provider.get('partial_knots',{}).items() if t in current_references},
        follow_frontier={t:v for t,v in provider.get('follow_frontier',{}).items() if t in current_references},
        modes=[row for row in provider.get('modes',[])if row['task_id']in current_references],
        attempt_counts={task:count for task,count in provider.get('attempt_counts',{}).items()
            if task in current_references},
        task_last_service_sequence={task:sequence for task,sequence in provider.get('task_last_service_sequence',{}).items()
            if task in current_references},
        attempted_entry_seeds=[row for row in provider.get('attempted_entry_seeds',[])
            if row['task_id']in current_references],
        retained_proposal_attempts=[row for row in provider.get('retained_proposal_attempts',[])
            if row['task_id']in current_references])
    # Physical gun-off paths remain valid; old curve progress must not resume.
    provider.pop('latest_output',None)
    return provider


def shared_static_edges(station):
    """Only previously sampled, stationary edges. Keys include robot, mount and sample count."""
    source=station.results_dir/'paper_mode_feedback'/'pooled_static.json'
    if not source.exists():return {}
    from paper_closed_loop_shared import constraint_binding
    pool=_read(source)
    if (pool['constraint']!=constraint_binding(station)[0] or
            pool['physical_components']!=station.paper_physical_components):return {}
    return {k:v for k,v in pool['edges'].items() if v.get('status')=='passed'}




def needs_bridge_reserve(qualified,targets):
    # A route owned by another arm cannot be bridged to the requested one.
    return any(targets is None or key[0] in targets for key in qualified)


def task_resume_outputs(provider,task_ids,reference,profile,physical_scene,output,*,target_robots=None):
    """Read real same-run fragments without losing older verified point progress."""
    selected=set(task_ids);candidates=set();rejected=[];valid=[];duplicates=[];validated={}
    run_id=Path(output).parents[1].name
    for row in provider.get('attempted_entry_seeds',[]):
        task=row['task_id'];saved=row.get('last_output')
        if task not in selected or not saved:continue
        path=Path(saved).resolve()
        if path.name!='generation' or path.parents[1].name!='cold_modes':
            rejected.append(dict(output=str(path),reason='invalid_generation_layout'));continue
        candidates.add(path)
        candidates.update(p.resolve()for p in path.parents[1].glob('*/generation')if p.is_dir())
    for path in sorted(candidates):
        try:
            previous=_read(path/'process_modes.json')
            references=_read(path.parent/'reference_curves.json')
            records={row['task_id']:row for row in previous['records']}
            tasks=selected&records.keys()
            if not tasks:continue
            if previous['profile_id']!=profile['profile_id']:
                raise ValueError('profile_or_frames_changed')
            for task in tasks:
                current=reference['current_task_references'][task]
                if (provider['source_task_references'].get(task)!=current or
                        references['current_task_references'].get(task)!=current):
                    raise ValueError('source_task_reference_changed')
                current_curve={k:v for k,v in reference['curves'][task].items()
                    if k not in ('source_sha256','reference_revision')}
                saved_curve={k:v for k,v in references['curves'][task].items()
                    if k not in ('source_sha256','reference_revision')}
                if saved_curve!=current_curve:raise ValueError('task_curve_changed')
            observations=path/'body_self_complete_observations.jsonl'
            if not observations.exists():observations=path/'body_self_observations.jsonl'
            rows=[json.loads(line)for line in observations.read_text('utf-8').splitlines()]
            if any(row['physical_scene']!=physical_scene for row in rows):
                raise ValueError('physical_scene_changed')
            validated[str(path)]=(previous,rows)
            valid.append(dict(path=str(path),source_run_id=path.parents[2].name,mtime_ns=(path/'process_modes.json').stat().st_mtime_ns,
                process_modes_sha256=sha256((path/'process_modes.json').read_bytes()).hexdigest(),
                task_ids=sorted(tasks),actual_service_task_ids=sorted(task for task in tasks if records[task].get('attempts')),
                observation_count=len(rows),
                failed_progress={task:records[task].get('failed_progress_memory',[])for task in tasks},
                partial_prefix_node_count={task:max((len(((attempt.get('failure')or{}).get(
                    'partial_point_follow')or attempt.get('point_proposal')or{}).get('q7',[]))
                    for attempt in records[task]['attempts']),default=0)for task in tasks}))
        except (OSError,ValueError,KeyError,TypeError)as error:
            rejected.append(dict(output=str(path),reason=str(error)))
    unique={}
    for row in sorted(valid,key=lambda row:(row['mtime_ns'],row['path'])):
        digest=row['process_modes_sha256']
        if digest in unique:duplicates.append(dict(output=unique[digest]['path'],same_process_modes_sha256=digest))
        unique[digest]=row
    histories=sorted(unique.values(),key=lambda row:(row['mtime_ns'],row['path']))
    # Reuse the observations already admitted by this same history walker.
    # Preserve one admitted work state per task through its original reachable anchor.
    observed_by_task={};latest_domains={};surface_sources={}
    for history in histories:
        records={row['task_id']:row for row in validated[history['path']][0]['records']}
        for task in history['task_ids']:
            latest_domains[task]=records[task].get('entry_search_domain',latest_domains.get(task,'local_seed_neighborhood'))
            pool=observed_by_task.setdefault(task,{})
            for row in validated[history['path']][1]:pool[row['robot_id'],row['tool_symbol'],tuple(row['q7'])]=row
    def learned_key(task,attempt,work):
        return(task,attempt['robot_id'],attempt['tool_symbol'],tuple(work['anchor_q7']),work['entry_source_u'],work['air_entry_path']['sha256'])
    closed_learned={}
    for history in histories:
        for record in validated[history['path']][0]['records']:
            task=record['task_id']
            if task not in history['task_ids']:continue
            for index,attempt in enumerate(record['attempts']):
                work=attempt.get('entry_continuation')or{}
                if (work.get('closed_gun') and work.get('q7') and not work.get('complete')
                        and work.get('physical_scene')==physical_scene and work.get('profile_id')==profile['profile_id']
                        and work.get('reference_revision')==reference['curves'][task]['reference_revision']
                        and (work.get('last_point_failure')or{}).get('reason')=='point_follow_body_or_self_clearance'):
                    q=work['q7'][-1]
                    row=observed_by_task[task].get((work['robot_id'],work['tool_symbol'],tuple(q)))
                    if row and row['valid'] and row['physical_scene']==physical_scene:
                        surface_sources.setdefault(task,[]).append(dict(robot_id=work['robot_id'],tool_symbol=work['tool_symbol'],
                            q7=q,goal=work['target_point_m']))
                if(work.get('policy')==V2_POLICY and not work.get('complete')
                        and attempt['status']=='geometry_guided_failure'and(attempt.get('failure')or{}).get('entry_phase')is True):
                    closed_learned[learned_key(task,attempt,work)]=(history['mtime_ns'],history['path'],index)
    pending={}
    for history in histories:
        for record in validated[history['path']][0]['records']:
            task=record['task_id']
            if task not in history['task_ids']:continue
            for attempt_index,attempt in enumerate(record['attempts']):
                if target_robots and task in target_robots and attempt['robot_id'] not in target_robots[task]:continue
                registered=attempt.get('entry_search_domain')=='registered_axes'
                if (latest_domains.get(task)=='registered_axes'and not registered
                        and(attempt.get('entry_continuation')or{}).get('policy')!=V2_POLICY):continue
                if registered:
                    partial=(attempt.get('failure')or{}).get('partial_point_follow')or attempt.get('point_proposal')or{}
                    point_qs=partial.get('q7')or[];us=partial.get('source_u')or[]
                    point_valid=bool(point_qs and len(point_qs)==len(us)
                        and partial.get('entry_source_u')in us and partial.get('geometry_checked_nodes_only')is True
                        and all(len(q)==7 and all(map(isfinite,q))for q in point_qs)and all(map(isfinite,us))
                        and all(b>a for a,b in zip(us,us[1:])))
                    point_rows=[observed_by_task[task].get((attempt['robot_id'],attempt['tool_symbol'],tuple(q)))for q in point_qs]
                    point_valid=point_valid and all(row is not None and row['valid']is True
                        and row['physical_scene']==physical_scene for row in point_rows)
                    state=(attempt.get('failure')or{}).get('point_search_state')or{};context=state.get('context')or{}
                    search_q=state.get('q7')or[]
                    witness=(observed_by_task[task].get((attempt['robot_id'],attempt['tool_symbol'],tuple(search_q)))
                        if len(search_q)==7 else None)
                    search_pending=(attempt.get('status')=='search_pending'
                        and state.get('policy')=='unfinished_fixed_point_contact_repair/v1'
                        and state.get('whole_state_accepted')is False and state.get('physical_scene')==physical_scene
                        and context.get('profile_id')==profile['profile_id']and context.get('physical_scene')==physical_scene
                        and context.get('robot_id')==attempt['robot_id']and context.get('tool_id')==attempt['tool_symbol']
                        and context.get('source_u')==attempt['entry_source_u']
                        and context.get('predecessor_q7')==attempt.get('point_follow_seed_q7')
                        and witness is not None and witness['physical_scene']==physical_scene and witness['valid']is False)
                    if not(point_valid or search_pending):continue
                    anchor_q=attempt['seed_q7']
                    if len(anchor_q)!=7 or not all(map(isfinite,anchor_q)):continue
                    # This is the original graph anchor, not a process node or invalid search q.
                    qs=[anchor_q];entry_u=attempt['entry_source_u']
                    rank=(3,max(us)-min(us)if us else 0.,len(point_qs),attempt.get('checked_samples',0),0,0)
                    if point_valid and len(us)>1 and max(us)>min(us):rank=(4.5,*rank[1:])
                else:
                    work=attempt.get('entry_continuation')or{};qs=work.get('q7',[]);fractions=work.get('fraction',[])
                    if work.get('policy')==V2_POLICY and not work.get('complete'):
                        closed=closed_learned.get(learned_key(task,attempt,work))
                        if closed is not None and(history['mtime_ns'],history['path'],attempt_index)<=closed:continue
                    if (work.get('policy')not in(V1_POLICY,V2_POLICY)
                            or work.get('profile_id')!=profile['profile_id']or work.get('physical_scene')!=physical_scene
                            or work.get('reference_revision')!=reference['curves'][task]['reference_revision']
                            or work.get('robot_id')!=attempt['robot_id']or work.get('tool_symbol')!=attempt['tool_symbol']
                            or (attempt.get('status')not in('search_pending','geometry_guided_failure')and work.get('complete')is not True)
                            or len(qs)<2 or len(qs)!=len(fractions)or fractions[0]!=0. or fractions[-1]<=0.
                            or any(b<=a for a,b in zip(fractions,fractions[1:]))
                            or qs[0]!=work.get('anchor_q7')or qs[0]!=attempt['seed_q7']
                            or len(work.get('edges',[]))!=len(qs)-1
                            or (work.get('complete')is True and fractions[-1]!=1.)):continue
                    if work['policy']==V2_POLICY and fractions!=entry_path_targets(work)[:len(fractions)]:continue
                    observations=[observed_by_task[task].get((attempt['robot_id'],attempt['tool_symbol'],tuple(q)))for q in qs]
                    if not all(row is not None and row['valid']and row['physical_scene']==physical_scene for row in observations):continue
                    partial=(attempt.get('failure')or{}).get('partial_point_follow')or attempt.get('point_proposal')or{}
                    us=partial.get('source_u',[]);points=dict(zip(map(float,us),partial.get('q7',[])))
                    same_endpoint=points.get(float(work['entry_source_u']))==qs[-1]
                    rank=((2,max(us)-min(us)if us and same_endpoint else 0.,len(us)if same_endpoint else 0,
                        attempt.get('checked_samples',0)if same_endpoint else 0,fractions[-1],len(qs))
                        if work.get('complete')is True else(1,fractions[-1],len(qs),0,0,0))
                    if work['policy']==V2_POLICY and(attempt.get('status')=='search_pending'or work.get('complete')):
                        rank=(5 if work.get('complete')else 4,*rank[1:])
                    if (work.get('complete')is True and same_endpoint and len(us)>1
                            and len(us)==len(partial.get('q7',[])) and all(0<=u<v<=1 for u,v in zip(us,us[1:]))
                            and partial.get('geometry_checked_nodes_only')is True):
                        point_rows=[observed_by_task[task].get((attempt['robot_id'],attempt['tool_symbol'],tuple(q)))for q in partial['q7']]
                        if all(row is not None and row['valid']is True and row['physical_scene']==physical_scene for row in point_rows):
                            # Keep the same progress ordering as the point planner before pruning anchors.
                            if us[0]==0. and us[-1]==1.:
                                rank=(6,1.,len(us),len((attempt.get('trajectory_repair')or{}).get('state',{}).get('history',[])),attempt.get('checked_samples',0),len(qs))
                            else:
                                rank=(4.5,us[-1]-us[0],len(us),attempt.get('checked_samples',0),fractions[-1],len(qs))
                    entry_u=work['entry_source_u']
                order=(rank,history['mtime_ns'],history['path'],attempt_index)
                row=dict(task_id=task,robot_id=attempt['robot_id'],tool_symbol=attempt['entry_anchor_tool_symbol'],
                    selected_tool_symbol=attempt['tool_symbol'],q7=qs[0],
                    entry_source_u=entry_u,entry_stage_progress=list(rank),
                    source_output=history['path'],process_modes_sha256=history['process_modes_sha256'],
                    current_static_or_joint_acceptance_inherited=False)
                if task not in pending or order>pending[task][0]:pending[task]=(order,row)
    pending_anchors=[row for _,row in pending.values()]
    _save(Path(output)/'resume_selection.json',dict(selected_task_ids=sorted(selected),current_run_id=run_id,
        status='matching_task_histories_selected'if histories else'no_matching_task_history',
        source='selected_task_last_output_same_run_cold_modes_siblings',global_latest_output_used=False,
        histories=histories,rejected=rejected,duplicate_process_modes=duplicates,pending_entry_anchors=pending_anchors,
        native_resume_scope='real observations and point prefixes from all histories; latest per-task service ledger; no saved solver frontier'))
    return dict(histories=histories,pending_entry_anchors=pending_anchors,surface_sources=surface_sources)


def current_reference_dataset(station,task_ids):
    """Fit the actual current ordered tasks, independently of any old mode."""
    from reference_curves import ReferenceCurve
    from route_reuse_components import task_reference
    source_sha=sha256((station.root/'source/source_station.json').read_bytes()).hexdigest()
    tasks={task:task_reference(station.seams[task])for task in task_ids}
    curves={task:ReferenceCurve.from_polyline(task,[node['xyz_m']for node in definition['nodes']],
        source_sha256=source_sha,preferred_fit_error_m=.0005,maximum_fit_error_m=.001).to_dict()
        for task,definition in tasks.items()}
    return dict(source_sha256=source_sha,curves=curves,current_task_references=tasks,
        input_scope='current_effective_source_tasks',historical_curve_file_used=False)


def generate_missing_modes(station,result,folder,geometry,progress=lambda _:None,*,
        max_tasks=2,task_wall_s=120.,maximum_queries_per_task=600,entry_follow_task_ids=(),
        caller_post_bridge_reservation=None,mode_strategy=None,target_robot_ids_by_task=None):
    """Generate a bounded real batch; all outputs stay in the user's results.

    `geometry` is the existing StationGeometrySource, not a new geometry model.
    A whole along-curve mode may be saved without an entry; allocation still
    requires exact retained-graph initial entry and exit reachability.
    """
    began=perf_counter();post_bridge_reservation=None
    import numpy as np
    from paper_closed_loop_shared import _pool
    from current_verified_playback import CurrentVerifiedPlayback
    from prepare_bidirectional_bridge_requests import build_graph,dijkstra
    from export_initial_corridor_mode_seeds import build_initial_corridor_seeds
    from generate_remaining_process_modes import run_mode_generation,qualified_current_proposal_keys
    from curve_mode_planner import CurveModePlanner
    from paper_contact_feedback import make_contact_models
    from lookahead_contact_activation import select_contact_constraints
    from mode_generation import SourceModeGenerator
    from route_reuse_components import task_reference
    if not isinstance(max_tasks,int) or not 1<=max_tasks<=4 or not 0<task_wall_s<=480 or not 1<=maximum_queries_per_task<=2500:
        raise ValueError('Cold planning requires a finite small batch and query budget')
    old=user_provider(station)
    modes,transfers,scope,pending,binding,points,bases=_pool(station,user_generated_provider=old)
    wanted=(set(result.get('unresolved_task_ids',[]))|set(target_robot_ids_by_task or{}))-set(binding['deferred_task_ids'])
    profile=station.scenario.profile.to_dict()
    target_robots={}if target_robot_ids_by_task is None else {t:set(rs)for t,rs in target_robot_ids_by_task.items()}
    if (not set(target_robots)<=wanted or any(not rs or not rs<=set(profile['robots'])for rs in target_robots.values())):
        raise ValueError('Requested execution alternatives must name current tasks and registered robots')
    if result['planning_profile_id']!=profile['profile_id'] or result['constraint']!=binding:
        raise ValueError('Cold planning must use the current assignment scene and rail profile')
    mode_by_task={}
    for mode in modes:
        if mode['task_id']in wanted:mode_by_task.setdefault(mode['task_id'],mode)
    output=Path(folder)/'cold_modes'/uuid4().hex;output.mkdir(parents=True)
    resources=(input_backend()/'paper_algorithm_inputs')
    reference=current_reference_dataset(station,wanted)
    _save(output/'reference_curves.json',reference)
    _save(output/'generation_trigger.json',dict(entry_follow_task_ids=sorted(set(entry_follow_task_ids)&wanted),
        target_robot_ids_by_task={t:sorted(rs)for t,rs in target_robots.items()},
        current_source_mode_ids=[m['mode_id']for m in modes if m['task_id']in wanted],
        old_modes_retained=True,budget_pending_never_eliminates_a_mode=True))
    from refresh_process_proposals import refresh_available_proposals
    entry_follow=set(entry_follow_task_ids)&wanted
    refresh_wanted=wanted-entry_follow
    refreshed=(refresh_available_proposals(station,refresh_wanted,old,reference,geometry,output,progress,
        max_tasks=max_tasks,max_queries=maximum_queries_per_task,time_limit_s=min(60.,task_wall_s))if refresh_wanted else None)
    if entry_follow:
        progress(dict(stage='existing_mode_entry_follow',completed=0,total=len(entry_follow),
            message='保留已验沿胶模式，尝试当前图中的其他入口与喷口'))
    refresh_queries=0 if refreshed is None else refreshed['geometry_queries']
    if refreshed is not None:
        rows=refreshed.get('proposal_results',[])
        proposal_rejected=bool(rows)and all(row['status']=='current_curve_or_motion_constraint_failed'and
            (row['motion_constraint_failure']=='rail_interval' or
             max(row.get('maximum_curve_error_m')or 0.,row.get('maximum_original_error_m')or 0.)>.0015)
            for row in rows)
        if refreshed['generated_mode_count']or not proposal_rejected:return refreshed
        # Rejected old motion is a counterexample for the current task or rail domain.
        # It is not a budget-pending result and must not consume a whole click.
        old=user_provider(station)
        progress(dict(stage='changed_curve_regeneration',completed=0,total=len(wanted),
            message='旧运动不满足当前轨域或胶路，使用同一剩余预算重新生成沿胶和进退场'))
    def budget_pending(initial_count=0):
        receipt=dict(status='current_mode_generation_budget_pending',attempted_task_ids=[],completed_task_ids=[],
            retryable_task_ids=sorted(wanted),generated_mode_count=0,connected_mode_count=0,
            geometry_queries=refresh_queries,initial_geometry_queries=initial_count,
            old_proposal_recheck=refreshed,wall_s=perf_counter()-began,current_joint_verified=False,
            post_bridge_reservation=post_bridge_reservation)
        _save(output/'result.json',receipt);return receipt
    if maximum_queries_per_task-refresh_queries<=0 or perf_counter()-began>=task_wall_s:
        return budget_pending()
    auxiliary_file=resources/'auxiliary_air_paths.json'
    auxiliary=_read(auxiliary_file)if auxiliary_file.is_file()else None
    paths=qualified_auxiliary_paths(station,auxiliary_file,auxiliary)
    paths=[*paths,*transfers,*CurrentVerifiedPlayback(station).air_paths(),*old.get('paths',[])]
    for mode in modes:
        paths.append(dict(robot_id=mode['robot_id'],tool_symbol=mode['tool_symbol'],**mode['process'],
            air_path_id=mode['mode_id'],static_component=mode['static_component'],
            source_slices=[dict(mode_id=mode['mode_id'],process_curve_traversed_gun_off=True)]))
    _,edges=build_graph(paths)
    limits={r:np.vstack((p['fixed_rail_interval_m'],geometry.arm(r,p['source_initial_tool_symbol']).limits_rad))
        for r,p in profile['robots'].items()}
    edges=[e for e in edges if np.all(np.asarray(e['q7'])>=limits[e['robot_id']][:,0])
        and np.all(np.asarray(e['q7'])<=limits[e['robot_id']][:,1])]
    origin=({'candidate_request_id':result['candidate_request_id']}if 'candidate_request_id'in result else
        {'assignment_id':result['assignment_id']})
    graph_packet=dict(profile_id=profile['profile_id'],**origin,ownership_policy=binding['policy'],experience_edges=edges,
        task_modes=[dict(task_id=m['task_id'],robot_id=m['robot_id'],mode_id=m['mode_id'],
            process_first_q7=m['process']['q7'][0],process_last_q7=m['process']['q7'][-1])for m in mode_by_task.values()],
        initial_states={r:dict(q7=p['initial_q7'])for r,p in profile['robots'].items()},requests=[])
    for robot in profile['robots'].values():robot.setdefault('rail_bounds_e1_m',robot['fixed_rail_interval_m'])
    mounts=_read(station.root/'cad/tool_mount.json')
    initial_states={}
    for rid,robot in profile['robots'].items():
        if maximum_queries_per_task-refresh_queries-len(initial_states)<=0 or perf_counter()-began>=task_wall_s:
            return budget_pending(len(initial_states))
        q=np.asarray(robot['initial_q7']);tool=robot['source_initial_tool_symbol']
        if np.any(q<limits[rid][:,0])or np.any(q>limits[rid][:,1]):continue
        initial_states[rid]=dict(q7=q.tolist(),tool_symbol=tool,
            physical_tool_mount={**mounts,**mounts['variants'][tool]}['zero_tool_to_robot_matrix'],
            observation=geometry.check_static(rid,tool,q.tolist()))
    _save(output/'initial_state_observations.json',initial_states)
    generation_tasks=[]
    for task in sorted(wanted):
        seam=station.seams[task];rid=seam.get('robot_id')or seam.get('source_robot')
        if rid not in profile['robots']:rid=next(iter(profile['robots']))
        tool=next((n['tool_symbol']for n in seam['nodes']if n.get('tool_symbol')in mounts['variants']),
                  profile['robots'][rid]['source_initial_tool_symbol'])
        generation_tasks.append(dict(task_id=task,robot_id=rid,tool_symbol=tool,
            source_task_reference=task_reference(seam),reference_revision=reference['curves'][task]['reference_revision']))
    progress(dict(stage='cold_entry_search',completed=0,total=len(wanted),message='按当前胶路，从已验路径和当前初态寻找真实入口'))
    workspace=station.root.parent
    previous_entry_seeds=old.get('attempted_entry_seeds',[])
    physical_scene=sha256(json.dumps(dict(physical=station.paper_physical_components,
        frames={r:dict(world_from_base_zero_m=v['world_from_base_zero_m'],e1_world_displacement_per_m=v['e1_world_displacement_per_m'])
            for r,v in profile['robots'].items()}),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    def independent_point_seed(mode):
        if mode is None or mode.get('generation_metadata',{}).get('entry_search_domain')!='registered_axes':return None
        rid=mode['robot_id'];tool=mode['tool_symbol'];entry_u=mode['generation_metadata']['entry_source_u']
        sources={};eligible_paths=[]
        for path in paths:
            proof=path.get('static_component')or{}
            if (path['robot_id']!=rid or path['tool_symbol']!=tool
                    or any(t!=tool for t in path.get('tool_symbols',[path['tool_symbol']]*len(path['q7'])))
                    or np.any(np.asarray(path['q7'])<limits[rid][:,0])or np.any(np.asarray(path['q7'])>limits[rid][:,1])
                    or not(path.get('body_self_verified')is True or proof.get('time_invariant_body_self_available')is True)
                    or not(proof.get('current_required_sampling_complete')is True or proof.get('original_25ms_spatial_resolution_sufficient')is True)):continue
            sources[path.get('proposal_id',path.get('materialized_id',path.get('air_path_id')))]=path
            eligible_paths.append(path)
        # Filter before fastest-edge selection so an ineligible edge cannot hide a qualified one.
        seed_graphs,seed_edges=build_graph(eligible_paths);graph=seed_graphs.get(rid,{})
        initial=tuple(profile['robots'][rid]['initial_q7']);root_q=tuple(mode['process']['q7'][0])
        if initial not in graph or root_q not in graph:return None
        initial_nodes,_=dijkstra(graph,initial);target_nodes,previous=dijkstra(graph,root_q)
        process_nodes=set(map(tuple,mode['process']['q7']));candidates=set(target_nodes)-set(initial_nodes)-process_nodes
        if not candidates:return None
        speeds=np.r_[station.config['planning_rail_speed_limit_m_s'],np.deg2rad(station.config['planning_joint_speed_limits_deg_s'])]
        initial_qs=np.asarray(list(initial_nodes))
        def axis_time(q):return float(np.min(np.max(np.abs(initial_qs-np.asarray(q))/speeds,axis=1)))
        q=min(candidates,key=lambda v:(axis_time(v),target_nodes[v],v))
        _,eid,reverse=previous[q];edge=seed_edges[eid];source=sources[edge['source_path_id']]
        proof=source['static_component']
        return dict(task_id=mode['task_id'],robot_id=rid,tool_symbol=tool,q7=list(q),entry_source_u=entry_u,
            profile_id=profile['profile_id'],physical_scene=physical_scene,
            source_task_reference=reference['current_task_references'][mode['task_id']],source_mode_id=mode['mode_id'],
            axis_time_to_initial_s=axis_time(q),target_component_path_cost_s=target_nodes[q],
            axis_time_improvement_s=min(axis_time(v)for v in process_nodes)-axis_time(q),
            source_edge=dict(source_path_id=edge['source_path_id'],source_first_node=edge['source_first_node'],
                source_last_node=edge['source_last_node'],reverse=reverse,source_slices=edge['source_slices'],
                observation_file=proof.get('observation_file'),source_result_file=proof.get('source_result_file')),
            scope='unconnected_target_component_search_seed',initial_connection_inherited=False)
    resume=task_resume_outputs(old,sorted(wanted),reference,profile,physical_scene,output,target_robots=target_robots)
    seeds=build_initial_corridor_seeds(graph_packet,list(mode_by_task.values()),profile,workspace,reference['curves'],
        all_disconnected=True,source_packet='current_user_assignment_retained_air_graph',
        attempted_entry_seeds=previous_entry_seeds,generation_tasks=generation_tasks,initial_anchor_states=initial_states,
        pending_entry_anchors=resume['pending_entry_anchors'])
    for task in seeds['tasks']:
        allowed=target_robots.get(task['task_id'])
        if allowed is not None:
            task['entry_candidates']=[e for e in task['entry_candidates']if e['robot_id']in allowed]
            task['evaluated_robot_ids']=[r for r in task['evaluated_robot_ids']if r in allowed]
    attempts=old.get('attempt_counts',{})
    last_services=dict(old.get('task_last_service_sequence',{}))
    if 'task_last_service_sequence'not in old:
        latest=next((row for row in resume['histories']if row['path']==old.get('latest_output')),None)
        if latest is not None:
            last_services.update({task:1 for task in latest['actual_service_task_ids']})
    available=[t for t in seeds['tasks']if t['entry_candidates']]
    ready={row['task_id']for row in resume['pending_entry_anchors']if row['entry_stage_progress'][0]>=6}
    available.sort(key=lambda t:(0 if t['task_id']in ready else 1,last_services.get(t['task_id'],0),attempts.get(t['task_id'],0),
        min(e['distance_to_reference_m']for e in t['entry_candidates']),t['task_id']))
    selected=available[:max_tasks];task_ids=[t['task_id']for t in selected]
    if not task_ids:
        receipt=dict(attempted_task_ids=[],completed_task_ids=[],retryable_task_ids=sorted(wanted),
            generated_mode_count=0,connected_mode_count=0,geometry_queries=refresh_queries,
            initial_geometry_queries=len(initial_states),wall_s=perf_counter()-began,
            status='no_current_initial_corridor_candidate',long_air_bridge_generation=False)
        _save(output/'result.json',receipt);return receipt
    if set(task_ids)<=entry_follow and all(needs_bridge_reserve(
            qualified_current_proposal_keys(modes,t,profile['profile_id']),target_robots.get(t)) for t in task_ids):
        # Decide after actual selection; shared cold preparation has already been charged.
        elapsed=perf_counter()-began;remaining_wall=max(0.,task_wall_s-elapsed)
        used_queries=refresh_queries+len(initial_states);remaining_queries=max(0,maximum_queries_per_task-used_queries)
        caller_wall=0. if caller_post_bridge_reservation is None else caller_post_bridge_reservation['reserved_wall_s']
        caller_queries=0 if caller_post_bridge_reservation is None else caller_post_bridge_reservation['reserved_queries']
        reserved_wall=max(0.,(remaining_wall-caller_wall)*.5)
        reserved_queries=max(0,(remaining_queries-caller_queries+1)//2)
        post_bridge_reservation=dict(selected_task_ids=task_ids,reserved_wall_s=reserved_wall,
            reserved_queries=reserved_queries,caller_reserved_wall_s=caller_wall,caller_reserved_queries=caller_queries,
            preparation_wall_s=elapsed,preparation_queries=used_queries,
            original_wall_s=task_wall_s,original_maximum_queries=maximum_queries_per_task)
        task_wall_s=(elapsed+remaining_wall*.5 if caller_wall<=0. else elapsed+remaining_wall-reserved_wall)
        maximum_queries_per_task=(used_queries+remaining_queries//2 if caller_queries<=0 else used_queries+remaining_queries-reserved_queries)
    seeds['tasks']=selected
    anchor_ids={e['anchor_id']for t in selected for e in t['entry_candidates']}
    seeds['anchors']=[a for a in seeds['anchors']if a['anchor_id']in anchor_ids]
    requests=[]
    selected_tasks={t['task_id']:t for t in selected}
    clearance_trials=[]
    for task in task_ids:
        mode=mode_by_task.get(task)
        entries=sorted(selected_tasks[task]['entry_candidates'],key=lambda e:e['distance_to_reference_m'])
        targets=[]
        anchor_map={a['anchor_id']:a for a in seeds['anchors']}
        for entry in entries:
            anchor=anchor_map[entry['anchor_id']];rid=anchor['robot_id'];robot=profile['robots'][rid]
            if any(t['robot_id']==rid for t in targets):continue
            targets.append(dict(robot_id=rid,e1_bounds_m=robot['fixed_rail_interval_m'],
                initial_q7=robot['initial_q7'],seed_q7=anchor['q7']))
        if mode is None:
            retry=result.get('repair_task_selection',{}).get('outlet_retry')or{}
            reorient=({target['robot_id']for target in targets}
                      if retry.get('task')==task and not retry.get('continue_only') else ())
            templates=relative_templates(modes,targets,profile['robots'],geometry.arm,binding['policy']['center_y_m'],
                reorient=reorient)
            proposals={rid:h for rid,tpl in templates.items() if (h:=project_templates(tpl,points[task],task))}
            local=None
            if (not proposals and not reorient and not retry.get('continue_only')
                    and old.get('attempt_counts',{}).get(task,0)==1):
                # A connection in another region need not provide a nearby start here.
                local={}
                for entry in entries:
                    local.setdefault(anchor_map[entry['anchor_id']]['robot_id'],entry['distance_to_reference_m'])
                templates=relative_templates(modes,targets,profile['robots'],geometry.arm,
                    binding['policy']['center_y_m'],local_retry=True)
                for rid,tpl in templates.items():
                    suggestions=project_templates(tpl,points[task],task)
                    if any(nearer_projection(h,local[rid]) for h in suggestions.values()):
                        proposals[rid]={}
            if proposals:
                limit=maximum_queries_per_task-refresh_queries-len(initial_states)-1
                deadline=began+task_wall_s
                if reorient or local is not None:
                    # Keep at least 90% of the remaining query and time budgets for full routes.
                    limit=max(0,limit//10)
                    now=perf_counter()
                    deadline=now+max(0.,deadline-now)*.1
                trials=guide_tool(geometry,points[task],task,templates,proposals,mounts['variants'],limit,deadline,
                    wrist=bool(reorient and retry.get('wrist_priority')),local_distances=local)
                refresh_queries+=len(trials)
                clearance_trials.extend(dict(task_id=task,**item)for item in trials)
            for target in targets:
                rid=target['robot_id']
                if rid in proposals:
                    if rid in reorient:
                        checked={port:dict(h,reoriented_after_contact=True)for port,h in proposals[rid].items()
                                 if h.get('both_endpoints_checked')}
                        if checked:target['relative_seeds']=checked
                    elif local is not None:
                        checked={port:h for port,h in proposals[rid].items() if h.get('both_endpoints_checked')}
                        if checked:target['relative_seeds']=checked
                    else:target['relative_seeds']=proposals[rid]
            prior_rows=resume.get('surface_sources',{}).get(task,[])
            if prior_rows and old.get('attempt_counts',{}).get(task,0)>=2 and not retry.get('continue_only'):
                from surface_guided_entry import from_current_surfaces
                allowed={p['robot_id']for p in targets}
                prior_rows=[a for a in prior_rows if a['robot_id']in allowed and a['tool_symbol']in mounts['variants']]
                if prior_rows:
                    prior=min(prior_rows,key=lambda a:np.linalg.norm(geometry.arm(a['robot_id'],a['tool_symbol']).process_point(a['q7'])[0]-a['goal']))
                    available_queries=maximum_queries_per_task-refresh_queries-len(initial_states)
                    stop=perf_counter()+max(0.,began+task_wall_s-perf_counter())*.35
                    extra,details=from_current_surfaces(geometry,points[task],targets,mounts['variants'],prior,
                        available=lambda:perf_counter()<stop,max_checks=min(48,available_queries//5))
                    refresh_queries+=len(details)
                    clearance_trials.extend(dict(task_id=task,**item)for item in details)
                    for target in targets:
                        for port,seed in extra.get(target['robot_id'],{}).items():
                            previous=target.setdefault('relative_seeds',{}).get(port,{})
                            if not previous.get('both_endpoints_checked'):target['relative_seeds'][port]=seed
        first=entries[0];prior=anchor_map[first['anchor_id']]
        requests.append(dict(task_id=task,category='current_source_entry_mode_feedback',original_mode=mode,
            current_process_modes=[m for m in modes if m['task_id']==task],
            entry_pose_prior=dict(robot_id=prior['robot_id'],tool_symbol=prior['tool_symbol'],q7=prior['q7']),
            source_points_m=points[task],source_centroid_m=np.mean(points[task],axis=0).tolist(),
            targets=targets))
        point_seed=independent_point_seed(mode)
        if point_seed is not None:requests[-1]['independent_point_seed']=point_seed
    packet=dict(profile_id=profile['profile_id'],**origin,profile=profile,ownership_policy=binding['policy'],
        requests=requests,corridor_anchors={r:[dict(a,known_initial_component=True)for a in seeds['anchors']if a['robot_id']==r]
            for r in profile['robots']},joint_verified=False)
    _save(output/'requests.json',packet);_save(output/'entry_seeds.json',seeds)
    def source_factory(robot,tool,bounds):
        arm=geometry.arm(robot,tool)
        return SimpleNamespace(robot_id=robot,tool_id=tool,arm=arm,
            limits=np.vstack((bounds,arm.limits_rad)),context=SimpleNamespace(scene_hash=physical_scene))
    def observe(source,q):
        answer=geometry.check_static(source.robot_id,source.tool_id,q.tolist())
        return dict(self_clearance_m=answer['self_lower_bound_m'],self_pair=answer.get('limiting_self_parts'),
            body_scenarios=[dict(shift_m=s['shift_m'],clearance_m=s['lower_bound_m'],status=s['status'],pair=s['pair'],
                source=s.get('source'))for s in answer['body_scenarios']])
    pair_sequence=0
    def point_contacts(source,witness,valid_observations,*,limits,observation_file,diagnostic_file,budget_available,on_query):
        nonlocal pair_sequence
        resolution=np.asarray([.004,*([.01]*6)]);diagnostics=[];current_diagnostics=[]
        # Preserve the exact current whole-state receipt while passing its
        # measured fields to the existing finite contact-model constructor.
        current=dict(witness,observation_file=str(observation_file),
            self_lower_bound_m=witness['self_clearance_m'],limiting_self_parts=witness.get('self_pair'),
            body_scenarios=[dict(row,lower_bound_m=row['clearance_m'])for row in witness['body_scenarios']])
        def diagnose(q,pair,shift,contacts):
            nonlocal pair_sequence
            row=geometry.pair_surface_observation(source.robot_id,source.tool_id,q,pair,body_shift_m=shift,
                contacts=contacts,budget_available=budget_available,on_query=on_query)
            if row.get('actual_query_kinds'):
                pair_sequence+=1
                row.update(observation_id=pair_sequence,observation_file=str(diagnostic_file),physical_scene=physical_scene)
                with diagnostic_file.open('a',encoding='utf-8')as stream:
                    stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            diagnostics.append(row)
            if contacts and np.array_equal(np.asarray(q),np.asarray(witness['q7'])):
                current_diagnostics.append(row)
            return row
        # Leave interpolation margin in planning; actual 1mm acceptance is unchanged.
        raw_required_m=.001+geometry.geometry_module.NUMERICAL_GUARD_M+5e-6
        models=make_contact_models(current,diagnose=diagnose,valid_observations=valid_observations,
            axis_resolution=resolution,required_separation_m=raw_required_m,
            threshold_m=.006 if witness['valid']else .001)
        merit_complete=bool(current_diagnostics)and all(row['status']=='complete'
            and(row['distance_m']>0. or row['contacts'])for row in current_diagnostics)
        merit=None
        if merit_complete:
            violations=[max(0.,.001-witness['minimum_body_m'],.001-witness['self_clearance_m'])]
            for row in current_diagnostics:
                gap=(row['distance_m']if row['distance_m']>0. else
                    -max(0.,max(contact['penetration_depth_m']for contact in row['contacts'])))
                violations.append(max(0.,raw_required_m-gap))
            merit=max(violations)
        result=dict(radius_q7=(8.*resolution).tolist(),models=models,geometry_acceptance_claimed=False,
            actual_limiting_pair_merit_complete=merit_complete,actual_limiting_pair_violation_m=merit,
            diagnostic_references=[dict(observation_file=row['observation_file'],observation_id=row['observation_id'],
                robot_id=row['robot_id'],tool_symbol=row['tool_symbol'],q7=row['q7'],pair=row['pair'],
                body_shift_m=row['body_shift_m'],status=row['status'],actual_query_kinds=row['actual_query_kinds'])
                for row in diagnostics if row.get('observation_id')is not None])
        if not models:
            if any(row['status']!='complete'for row in diagnostics):status='contact_diagnostic_budget_pending'
            elif not diagnostics:status='actual_limiting_pair_unavailable'
            elif not any(row.get('distance_m',0.)>1e-9 for row in diagnostics):status='contact_orientation_anchor_unavailable'
            else:status='finite_contact_model_unavailable'
            return dict(result,status=status)
        for model in models:model.update(robot_id=source.robot_id,tool_symbol=source.tool_id,physical_scene=physical_scene)
        def value(model,q):
            transforms=geometry.transforms_at(source.robot_id,source.tool_id,q,model['pair'],body_shift_m=model['body_shift_m'])
            A=transforms[model['pair'][0]]
            first=A[:3,:3]@np.asarray(model['local_point_a'])+A[:3,3]
            if model.get('local_point_b')is not None:
                B=transforms[model['pair'][1]]
                second=B[:3,:3]@np.asarray(model['local_point_b'])+B[:3,3]
            else:second=np.asarray(model['body_point_world'])
            return float((first-second)@np.asarray(model['normal_world']))
        q=np.asarray(witness['q7'],float)
        current_contact_refs=set()
        for row in diagnostics:
            if(row['status']!='complete'or row['robot_id']!=source.robot_id or row['tool_symbol']!=source.tool_id
                    or row['physical_scene']!=physical_scene):continue
            reference=(row['observation_file'],row['observation_id'])
            if np.array_equal(np.asarray(row['q7']),q)and'pair_contact'in row['actual_query_kinds']:
                current_contact_refs.add(reference)
        current_witness_indices=[index for index,model in enumerate(models)
            if np.array_equal(np.asarray(model['reference_q7']),q)
            and model['source']=='actual_current_FCL_contact_object_order'
            and model['robot_id']==source.robot_id and model['tool_symbol']==source.tool_id
            and model['physical_scene']==physical_scene
            and model['actual_pair_distance_m']<=0. and model['actual_penetration_depth_m']>0.
            and(model['diagnostic_reference']['observation_file'],model['diagnostic_reference']['observation_id'])in current_contact_refs]
        selection=select_contact_constraints(models,q,q,limits,resolution,value,
            raw_required_m=raw_required_m,
            history_plane_policy='all_local',current_witness_model_indices=current_witness_indices)
        return dict(result,status='ready'if selection['A']else'current_contact_constraints_inactive',
            A=selection['A'],rhs=selection['rhs'],linear_constraints=selection['linear'],activation_audit=selection['audit'],
            current_witness_model_indices=current_witness_indices)
    def trajectory_model_factory(source):
        # Only rigid-transform arithmetic is cached here. Every acceptance still
        # goes through observe/check_static with the active scene's full CAD.
        from functools import lru_cache
        arm=source.arm;parts={part.name:i for i,part in enumerate(geometry.geometry.parts)}
        @lru_cache(maxsize=1024)
        def transforms(values):
            q=np.asarray(values);chain=arm.transforms(q)
            return(*chain,*geometry.geometry_module.auxiliary_transforms(chain,q,np.asarray(arm.pivots[1])),arm.tool(q))
        def value(model,q):
            tx=transforms(tuple(map(float,q)));shift=model['body_shift_m']
            def t(name):
                if name not in parts:return np.eye(4)
                T=tx[parts[name]].copy();T[1,3]-=shift;return T
            A=t(model['pair'][0]);first=A[:3,:3]@np.asarray(model['local_point_a'])+A[:3,3]
            if model.get('local_point_b')is None:second=np.asarray(model['body_point_world'])
            else:
                B=t(model['pair'][1]);second=B[:3,:3]@np.asarray(model['local_point_b'])+B[:3,3]
            return float((first-second)@np.asarray(model['normal_world']))
        def point(q):
            p,axis,J,axisJ=arm.point_and_jacobian(q);return p,J
        return dict(point_and_jacobian=point,model_value=value,bounds=source.limits,
            axis_step_limits=np.r_[.004,np.full(6,.02)],model_radius=np.r_[.032,np.full(6,.08)],
            numerical_guard_m=geometry.geometry_module.NUMERICAL_GUARD_M)
    last_progress=0.
    def relay(event):
        nonlocal last_progress
        task=event.get('task_id','');stage=event['stage']
        if stage in {'point_follow_candidate','candidate_result'} and perf_counter()-last_progress<.5:return
        last_progress=perf_counter()
        labels={'started':'准备本轮补路','task_started':'选择可达入口','entry_candidate_order':'比较入口和实体喷口',
            'point_follow_candidate':'求解连续沿胶运动','candidate_result':'复核整条加工运动',
            'corridor_connections':'连接关胶进场与退出','task_finished':'保存本轮路线结果','completed':'本轮补路结束',
            'target_budget_started':f"开始计算 {event.get('robot_id','')} 的候选路线",
            'target_budget_finished':f"完成 {event.get('robot_id','')} 本轮搜索，保留其他执行臂的计算额度"}
        progress(dict(stage='cold_'+stage,completed=0,total=len(task_ids),task_id=task,
            message=f"补全胶路 {task}：{labels.get(stage,'更新路线候选')}",
            details={k:event[k]for k in ('stage','task_id','robot_id','status','elapsed_s','actual_fresh_queries','fraction','candidate_count','learned_candidate_count')if k in event}))
    histories=[row for row in resume['histories']if set(row['task_ids'])&set(task_ids)]
    prior=[Path(row['path'])for row in histories]
    selection=_read(output/'resume_selection.json')
    selection.update(candidate_history_task_ids=sorted(wanted),selected_task_ids=task_ids,histories=histories,
        task_selection_policy='complete_verified_point_route_first_then_least_recent_actual_attempt',
        task_last_service_sequence_before=last_services,
        status='matching_task_histories_selected'if histories else'no_matching_task_history',
        pending_entry_anchors=[row for row in resume['pending_entry_anchors']if row['task_id']in task_ids])
    _save(output/'resume_selection.json',selection)
    remaining_wall=task_wall_s-(perf_counter()-began)
    remaining_queries=maximum_queries_per_task-refresh_queries-len(initial_states)
    if remaining_wall<=0 or remaining_queries<=0:return budget_pending(len(initial_states))
    args=SimpleNamespace(runtime=output,input=output/'requests.json',entry_corridor_input=output/'entry_seeds.json',
        output=output/'generation',task_ids=task_ids,cpu_slot=0,task_wall_s=float(remaining_wall),
        maximum_queries_per_task=int(remaining_queries),resume_outputs=prior,wide_orientations=True,
        translation_distance_bound=True,max_modes_per_task=1,connect_known_corridors=True,follow_reference_orientation=True,
        continuous_branch_count=1,entry_relax_to_reference=True,entry_point_only=True,point_nullspace_repair=True,
        point_branch_backtracking=True)
    # Use the current scene's actual profile and retained process commands.
    # The portable app has no dependency on an old source_zero_data directory.
    current_config=dict(parks={r:p['initial_q7']for r,p in profile['robots'].items()},
        rail_bounds_m={r:p['fixed_rail_interval_m']for r,p in profile['robots'].items()},
        profile_id=profile['profile_id'])
    current_commands=dict(assignments=[dict(robot_id=m['robot_id'],candidate_id=m['mode_id'],seam_id=m['task_id'])for m in modes],
        routes={m['mode_id']:dict(segment_id=m['task_id'],tool_symbol=m['tool_symbol'],
            phases=dict(process=dict(q=m['process']['q7'],t_s=m['process']['time_s'])))for m in modes},
        source='current_scene_reachable_mode_provider')
    _save(output/'current_kinematic_config.json',current_config);_save(output/'current_seed_commands.json',current_commands)
    generator=SourceModeGenerator(workspace=workspace,commands_file=output/'current_seed_commands.json',
        config_file=output/'current_kinematic_config.json')
    for rid in profile['robots']:
        for tool in mounts['variants']:
            generator._arms[(rid,tool)]=geometry.arm(rid,tool)
    planner=CurveModePlanner(workspace,reference,generator=generator,heldout_task_ids=())
    remaining_wall=task_wall_s-(perf_counter()-began)
    if remaining_wall<=0:return budget_pending(len(initial_states))
    args.task_wall_s=float(remaining_wall)
    generated=run_mode_generation(args,workspace=workspace,reference_dataset=reference,source_factory=source_factory,
        observation_callback=observe,progress_callback=relay,slot_context=nullcontext(),planner=planner,
        point_contact_callback=point_contacts,mode_strategy=mode_strategy,trajectory_model_factory=trajectory_model_factory)
    observation_file=args.output/'body_self_observations.jsonl'
    observations={r['observation_id']:r for r in map(json.loads,observation_file.read_text('utf-8').splitlines())}
    mode_map={m['mode_id']:m for m in old.get('modes',[])};air_map={p['air_path_id']:p for p in old.get('paths',[])}
    source_refs=dict(old.get('source_task_references',{}));connected=[]
    # Failed and budget-pending attempts belong to this task revision too.
    source_refs.update({task:task_reference(station.seams[task])for task in task_ids})
    def annotate(component):
        samples=[observations[i]for i in component['observation_ids']]
        component.update(observation_file=str(observation_file),source_result_file=str(args.output/'process_modes.json'),
            physical_scene=physical_scene,current_required_sampling_complete=True,
            minimum_body_m=min(r['minimum_body_m']for r in samples),minimum_self_m=min(r['self_clearance_m']for r in samples))
    def add_air(path):
        path=dict(path);annotate(path['static_component'])
        path.update(tool_symbol=path['tool_symbols'][-1],current_numeric_pass=True,current_connection_verified=False)
        air_map[path['air_path_id']]=path
    # These are real gun-off dense edges, including a budget-stopped safe
    # prefix. Their evidence survives even when no whole glue mode was made.
    for path in generated['air_prefixes']:
        if (path.get('body_self_verified')is not True
                or path['static_component'].get('current_required_sampling_complete')is not True
                or any(path['glue_on'])):
            raise ValueError('Only independently qualified gun-off entry edges enter the retained graph')
        add_air(path)
    for mode in generated['modes']:
        if not mode.get('body_self_verified'):continue
        annotate(mode['static_component']);mode_map[mode['mode_id']]=allocation_mode(mode)
        source_refs[mode['task_id']]=task_reference(station.seams[mode['task_id']])
        air_map['process_air:'+mode['mode_id']]=dict(air_path_id='process_air:'+mode['mode_id'],robot_id=mode['robot_id'],
            tool_symbol=mode['tool_symbol'],**mode['process'],tool_symbols=[mode['tool_symbol']]*len(mode['process']['q7']),
            glue_on=False,current_numeric_pass=True,current_connection_verified=False,static_component=mode['static_component'],
            source_slices=[dict(source_result_file=str(args.output/'process_modes.json'),mode_id=mode['mode_id'],process_curve_traversed_gun_off=True)])
        for link in [*mode.get('air_connections',[]),*mode.get('air_prefixes',[])]:add_air(link)
        if mode.get('air_connections'):connected.append(mode['task_id'])
    for task in task_ids:attempts[task]=attempts.get(task,0)+1
    actual_services={record['task_id']for record in generated['records']if record.get('attempts')}
    if actual_services:
        service_sequence=max(last_services.values(),default=0)+1
        last_services.update({task:service_sequence for task in actual_services})
    entry_memory={(a['task_id'],a['robot_id'],a['tool_symbol'],tuple(round(float(v),10)for v in a['q7'])):a
        for a in previous_entry_seeds}
    for record in generated['records']:
        for attempt in record['attempts']:
            if attempt.get('seed_q7')is None:continue
            q=attempt['seed_q7'];key=(record['task_id'],attempt['robot_id'],attempt['tool_symbol'],
                tuple(round(float(v),10)for v in q))
            entry_memory[key]=dict(task_id=record['task_id'],robot_id=attempt['robot_id'],
                tool_symbol=attempt['tool_symbol'],q7=q,last_output=str(args.output),
                last_reason=(attempt.get('failure')or{}).get('reason'),not_an_unreachable_certificate=True)
    partials=dict(old.get('partial_knots',{}))
    frontier=follow_frontier(old.get('follow_frontier',{}),generated['records'],attempts,partials)
    provider=dict(old,schema='user_entry_mode_feedback/v1',profile_id=profile['profile_id'],
        follow_frontier=frontier,partial_knots=partials,
        physical_components=station.paper_physical_components,source_task_references=source_refs,
        base_frames={r:dict(world_from_base_zero_m=v['world_from_base_zero_m'],e1_world_displacement_per_m=v['e1_world_displacement_per_m'])
            for r,v in profile['robots'].items()},modes=list(mode_map.values()),paths=list(air_map.values()),
        attempt_counts=attempts,task_last_service_sequence=last_services,attempted_entry_seeds=list(entry_memory.values()),
        latest_output=str(args.output),joint_evidence_inherited=False)
    _save(provider_path(station),provider)
    receipt=dict(attempted_task_ids=task_ids,completed_task_ids=sorted(set(connected)),
        retryable_task_ids=sorted(wanted-set(connected)),generated_mode_count=len(generated['modes']),
        connected_mode_count=len(connected),geometry_queries=refresh_queries+generated['fresh_geometry_queries'],
        clearance_trial_queries=len(clearance_trials),clearance_trials=clearance_trials,
        actual_pair_diagnostic_queries=generated['actual_pair_diagnostic_queries'],
        qualified_gun_off_entry_prefix_count=len(generated['air_prefixes']),
        new_entry_prefixes_are_not_process_completion=True,
        initial_geometry_queries=len(initial_states),current_source_reference_file=str(output/'reference_curves.json'),
        provider_path=str(provider_path(station)),observation_file=str(observation_file),
        raw_output=str(args.output),old_proposal_recheck=refreshed,wall_s=perf_counter()-began,
        generation_budget=dict(maximum_queries=maximum_queries_per_task,wall_s=task_wall_s,
            remaining_queries=max(0,maximum_queries_per_task-refresh_queries-len(initial_states)-generated['fresh_geometry_queries']),
            remaining_wall_s=max(0.,task_wall_s-(perf_counter()-began))),
        post_bridge_reservation=post_bridge_reservation,long_air_bridge_generation=False,current_joint_verified=False)
    if target_robot_ids_by_task:
        from sdk_candidate_expansion import partial_service
        receipt['partial_services']={t:{r:partial_service(generated['records'],t,r)for r in rs}
                                     for t,rs in target_robot_ids_by_task.items()}
    strategy_records=[dict(task_id=r['task_id'],**r['learned_mode_strategy'])for r in generated['records']if 'learned_mode_strategy'in r]
    receipt.update(learned_mode_strategy_called=bool(strategy_records),mode_strategy_inference_count=len(strategy_records),
        mode_strategy_records=strategy_records)
    _save(output/'result.json',receipt);return receipt
