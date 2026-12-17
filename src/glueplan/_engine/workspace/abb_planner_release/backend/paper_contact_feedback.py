"""Finite local models from current Station pair observations, no CAD loader."""
import numpy as np


def make_contact_models(witness,*,diagnose,valid_observations,axis_resolution,
                        required_separation_m,threshold_m=.001):
    """A positive pair anchor or local plane is never whole-state acceptance."""
    # A pose can violate self and body separation at the same time. Keep
    # both measured sources; selecting only the first makes repairs alternate.
    contexts=([(witness['limiting_self_parts'],0.)]
        if witness.get('self_lower_bound_m',float('inf'))<threshold_m and witness.get('limiting_self_parts')else[])
    contexts.extend((x['pair'],float(x['shift_m']))for x in witness.get('body_scenarios',[])
        if x.get('pair')and(x['lower_bound_m']<threshold_m or x['status']!='separated'))
    if not contexts and witness.get('pair'):contexts=[(witness['pair'],0.)]
    q=np.asarray(witness['q7'],float);resolution=np.asarray(axis_resolution,float)
    candidates=sorted(valid_observations,key=lambda r:float(np.linalg.norm((np.asarray(r['q7'])-q)/resolution)))[:12]
    models=[];seen=set()
    for pair,shift in contexts:
        key=(tuple(pair),shift)
        if key in seen:continue
        seen.add(key);actual=diagnose(q.tolist(),pair,shift,True)
        if actual.get('status')!='complete':continue
        is_self=actual['second_transform']is not None;rows=[];anchor=None
        if actual['distance_m']<=0. and actual['contacts']:
            T=np.asarray(actual['first_transform']);B=np.asarray(actual['second_transform'])if is_self else None
            seen_contacts=set()
            for contact in sorted(actual['contacts'],key=lambda row:row['penetration_depth_m'],reverse=True):
                n=np.asarray(contact['normal'],float);depth=float(contact['penetration_depth_m'])
                if (not np.isfinite(n).all()or np.linalg.norm(n)<1e-10
                        or not np.isfinite(depth)or depth<=0.):continue
                key=(tuple(contact['position']),tuple(contact['normal']))
                if key in seen_contacts:continue
                seen_contacts.add(key)
                # collide(A,B) reports o1-to-o2; this local gap is (A-B).n.
                n=-n/np.linalg.norm(n)
                point=np.asarray(contact['position']);point_b=point+n*depth
                rows.append(dict(local_point_a=(T[:3,:3].T@(point-T[:3,3])).tolist(),
                    local_point_b=(B[:3,:3].T@(point_b-B[:3,3])).tolist()if is_self else None,
                    body_point_world=point_b.tolist()if not is_self else None,normal_world=n.tolist(),
                    actual_penetration_depth_m=depth,source='actual_current_FCL_contact_object_order'))
                if len(rows)==3:break
        if not rows:
            anchor=actual if actual['distance_m']>1e-9 else None
            if anchor is None:
                for record in candidates:
                    trial=diagnose(record['q7'],pair,shift,False)
                    if trial.get('status')=='budget_pending':break
                    if trial.get('status')=='complete'and trial['distance_m']>1e-9:anchor=trial;break
            if anchor is None:continue
            nearest=np.asarray(anchor['nearest_points']);normal=nearest[0]-nearest[1]
            if not np.isfinite(normal).all()or np.linalg.norm(normal)<1e-10:continue
            normal/=np.linalg.norm(normal)
            T=np.asarray(anchor['first_transform']);B=np.asarray(anchor['second_transform'])if is_self else None
            rows.append(dict(local_point_a=(T[:3,:3].T@(nearest[0]-T[:3,3])).tolist(),
                local_point_b=(B[:3,:3].T@(nearest[1]-B[:3,3])).tolist()if is_self else None,
                body_point_world=nearest[1].tolist()if not is_self else None,normal_world=normal.tolist(),
                source='actual_positive_pair_local_reference'))
        for row in rows:
            row.update(pair=list(pair),reference_q7=q.tolist(),body_shift_m=shift,
                required_local_separation_m=float(required_separation_m),actual_pair_distance_m=actual['distance_m'],
                diagnostic_reference={k:actual[k]for k in('observation_file','observation_id')},
                local_plane_only=True,whole_state_accepted=False)
            if anchor is not None:
                row.update(positive_orientation_q7=anchor['q7'],positive_orientation_distance_m=anchor['distance_m'],
                    orientation_reference={k:anchor[k]for k in('observation_file','observation_id')})
        models.extend(rows)
    return models


def displaced_rail_candidate(arm,states,delta_m,*,position_tol_m,axis_tol_deg,wrist_offset_rad=None):
    """Retain a moving rail profile and the active outlet by shifting the rail origin of motion.

    The station zero and registered interval stay fixed. Free roll permits a
    minimum-norm joint correction. The caller must re-time and check all edges.
    """
    states=np.asarray(states,float)
    bounds=np.asarray(arm.axis_bounds,float)
    if (states.ndim!=2 or not len(states) or states.shape[1]!=len(bounds)
            or not np.isfinite(states).all() or not np.isfinite(delta_m)
            or not 0<axis_tol_deg<=180 or not 0<position_tol_m):
        raise ValueError('Invalid rail proposal or tolerances')
    def stop(status,i):
        return dict(status=status,index=i,accepted=False)
    shifted=states.copy()
    shifted[:,0]+=delta_m
    outside=np.flatnonzero(np.any((shifted<bounds[:,0])|(shifted>bounds[:,1]),axis=1))
    if len(outside):return stop('axis_bounds',int(outside[0]))
    cosine=np.cos(np.deg2rad(axis_tol_deg))
    errors=[]
    for i,(original,x) in enumerate(zip(states,shifted)):
        tip,axis,_=arm.process_point(original)
        for _ in range(24):
            point,direction,J,K=arm.point_and_jacobian(x)
            if np.linalg.norm(tip-point)<min(5.e-5,position_tol_m) and axis@direction>max(.99999,cosine):break
            matrix=np.vstack((J[:,1:],.25*K[:,1:]))
            correction=np.linalg.lstsq(matrix,np.r_[tip-point,.25*(axis-direction)],rcond=1.e-5)[0]
            x[1:]=np.clip(x[1:]+np.clip(correction,-.15,.15),*bounds[1:].T)
        p,d,_=arm.process_point(x)
        residual=float(np.linalg.norm(tip-p))
        if not (residual<=position_tol_m and axis@d>=cosine):return stop('pose_unresolved',i)
        errors.append(residual)
    if wrist_offset_rad is not None:
        offsets=np.asarray(wrist_offset_rad,float)
        if offsets.shape!=(len(states),) or not np.isfinite(offsets).all():
            raise ValueError('One wrist offset per original waypoint required')
        errors=[]
        for i,(original,x,offset) in enumerate(zip(states,shifted,offsets)):
            target=x[-1]+offset
            if not bounds[-1,0]<=target<=bounds[-1,1]:return stop('wrist_bounds',i)
            tip,axis,_=arm.process_point(original)
            for _ in range(28):
                p,d,J,K=arm.point_and_jacobian(x)
                A=np.vstack((J[:,1:],.15*K[:,1:],np.eye(len(x)-1)[-1]*.2))
                rhs=np.r_[tip-p,.15*(axis-d),.2*(target-x[-1])]
                if np.linalg.norm(rhs)<1.e-5:break
                step=np.linalg.lstsq(A,rhs,rcond=1.e-5)[0]
                x[1:]=np.clip(x[1:]+np.clip(step,-.15,.15),*bounds[1:].T)
            p,d,_=arm.process_point(x)
            residual=float(np.linalg.norm(tip-p))
            if not (residual<=position_tol_m and axis@d>=cosine and abs(target-x[-1])<1.e-4):
                return stop('wrist_unresolved',i)
            errors.append(residual)
    return dict(status='proposed',q7=shifted.tolist(),offset_m=float(delta_m),
                max_relative_error_m=max(errors),accepted=False)


def connect_air_frontier(start,goal,*,bounds,axis_resolution,observe,diagnose,gap_at,
                         budget_available,planning_gap_m,max_steps=None,max_updates=12):
    """Connect two current poses by relaxing only intermediate gun-off commands.

    Directions are ordered by the caller. Local contact planes expire as the
    arm moves. No edges or process points are certified by this proposal.
    """
    from scipy.optimize import least_squares
    limits=np.asarray(bounds,float)
    scale=4.5*np.asarray(axis_resolution,float)
    q=np.asarray(start,float);target=np.asarray(goal,float)
    if (q.shape!=target.shape or q.shape!=scale.shape or limits.shape!=(len(q),2)
            or not np.all(np.isfinite(scale)&(scale>0)) or not np.all(limits[:,0]<limits[:,1])
            or not np.isfinite(planning_gap_m) or planning_gap_m<=0):
        raise ValueError('Expected positive axis resolutions, clearance and ordered limits')
    if not all(np.all((x>=limits[:,0])&(x<=limits[:,1])) for x in (q,target)):
        raise ValueError('Endpoint outside registered limits')
    straight_steps=int(np.ceil(np.linalg.norm((target-q)/scale)))
    if max_steps is None:
        # One nominal advance has unit length in scaled axis space. Leave
        # room for contact corrections without enlarging a single advance.
        max_steps=max(95,straight_steps+int(np.ceil(np.sqrt(straight_steps))))
    path=[q.tolist()];bank=[]
    step=1.;reductions=0
    def result(status):
        return dict(status=status,q7=path,step_reductions=reductions,accepted=False,dense_verification_complete=False,
                    straight_steps=straight_steps,step_budget=max_steps,
                    remaining_scaled_distance=float(np.linalg.norm((target-np.asarray(path[-1]))/scale)))
    if np.array_equal(q,target):return result('same_pose')
    for _ in range(max_steps):
        dist=np.linalg.norm((target-q)/scale)
        guide=q+(target-q)/max(1.,dist/step)
        bank=[m for m in bank if np.max(np.abs((q-m['reference_q7'])/scale))<2.]
        def residual(x):
            return np.r_[.00032*(x-guide)/scale,[min(0.,gap_at(m,x)-planning_gap_m) for m in bank]]
        for _ in range(max_updates):
            if not budget_available():return result('search_budget_pending')
            x=least_squares(residual,guide,bounds=limits.T,max_nfev=24).x if bank else guide
            if dist<=step and np.max(abs((x-target)/scale))<.05:x=target
            if not budget_available():return result('search_budget_pending')
            z=observe(x)
            if z['valid']:break
            if not budget_available():return result('search_budget_pending')
            models=diagnose(z)
            if not models:return result('contact_model_unavailable')
            bank.extend(models)
        else:
            if step<=.25:return result('correction_limit')
            # Rebuild contact planes near the last valid state. A longer trial
            # may have fitted a different face across the edge of an aperture.
            step*=.5;reductions+=1;bank=[]
            continue
        if np.array_equal(x,target):
            path.append(x.tolist())
            return result('proposed')
        if np.linalg.norm((q-x)/scale)<.025:return result('stall')
        q=x;path.append(q.tolist())
        step=min(1.,step*1.25)
    return result('step_limit')


def repair_air_chord(start,goal,*,bounds,axis_resolution,observe,diagnose,gap_at,
                      budget_available,planning_gap_m,max_updates=8,failed_fractions=()):
    """Insert a gun-off waypoint. Retain observations from both adjacent edges."""
    from scipy.optimize import least_squares
    x,y=np.asarray(start,float),np.asarray(goal,float)
    limits=np.asarray(bounds,float);scale=np.asarray(axis_resolution,float)
    if (max_updates<1 or scale.shape!=x.shape or y.shape!=x.shape or not np.all(scale>0)
            or limits.shape!=(len(x),2)or not 0<planning_gap_m):
        raise ValueError('Expected positive axis resolution and planning clearance')
    if not all(np.all((z>=limits[:,0])&(z<=limits[:,1])) for z in (x,y)):
        raise ValueError('Air endpoints outside station limits')
    def result(status,**kw):return dict(status=status,accepted=False,dense_verification_complete=False,**kw)
    seed=(x+y)/2;initial=[]
    for f in (.2,.8,.5):
        if not budget_available():return result('search_budget_pending')
        witness=observe(x+f*(y-x))
        if not witness['valid']:
            if not budget_available():return result('search_budget_pending')
            initial.extend(diagnose(witness))
    if not initial:return result('contact_model_unavailable')
    for sign in (1,-1):
        bank=[(m,.5)for m in initial]
        previous=None
        for iteration in range(max_updates):
            if not budget_available():return result('search_budget_pending')
            def residual(u):
                return np.r_[.00012*(u-seed)/scale,[min(0.,sign*gap_at(m,(1-abs(2*f-1))*u+
                    max(0,1-2*f)*x+max(0,2*f-1)*y)-planning_gap_m)for m,f in bank]]
            w=least_squares(residual,seed,bounds=limits.T,max_nfev=45).x
            hits=0
            for f in (.5,.25,.75,.125,.875,.375,.625):
                if not budget_available():return result('search_budget_pending')
                z=observe((1-abs(2*f-1))*w+max(0,1-2*f)*x+max(0,2*f-1)*y)
                if not z['valid']:
                    if not budget_available():return result('search_budget_pending')
                    hits+=1;bank.extend((m,f)for m in diagnose(z))
                    if hits>=2:break
            if not hits:break
            if previous is not None and np.linalg.norm((w-previous)/scale)<.01:break
            previous=w
        if hits:continue
        # Once on a feasible side, maintain the signed separation at both ends.
        center=w.copy();local=[]
        for correction in range(max_updates):
            if not budget_available():return result('search_budget_pending')
            if local:
                def fine(u):
                    return np.r_[.0003*(u-center)/scale,[min(0.,gap_at(m,z+f*(u-z))-
                        .65*planning_gap_m) for m,f,z in local]]
                w=least_squares(fine,center,bounds=limits.T,max_nfev=40).x
            hits=0
            for base in (x,y):
                for f in dict.fromkeys((.15,.2,.1,.25,.3,.35,.5,.7,.9,*failed_fractions)):
                    if not 0<f<1:raise ValueError('Expected an interior edge fraction')
                    if not budget_available():return result('search_budget_pending')
                    z=observe(base+f*(w-base))
                    if not z['valid']:
                        if not budget_available():return result('search_budget_pending')
                        hits+=1;local.extend((m,f,base) for m in diagnose(z))
            if not hits:return result('proposed',q7=[x.tolist(),w.tolist(),y.tolist()],
                direction=sign,initial_steps=iteration+1,refinement_steps=correction)
    return result('correction_limit')


def air_anchors(paths,process,axis_resolution,limit=5,*,separation=None):
    """Rank current-run entry points on the same arm in normalized joint space."""
    scale=4.5*np.asarray(axis_resolution,float)
    targets=np.asarray(process,float)
    spacing=scale*7 if separation is None else np.asarray(separation,float)
    if spacing.shape!=scale.shape or not np.all(np.isfinite(spacing)&(spacing>0)):
        raise ValueError('Expected positive per-axis spacing')
    candidates=[]
    for key,path in paths.items():
        for i,q in enumerate(path):
            distances=np.linalg.norm((targets-q)/scale,axis=1)
            j=int(np.argmin(distances))
            candidates.append((float(distances[j]),key,i,j))
    chosen=[]
    reserve=[]
    seen=set()
    ordered=sorted(candidates)
    if len(targets)>=3 and limit>=3:
        # Keep the nearest anchor, then offer distinct parts of the process
        # before spending another attempt on the same approach region.
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(targets,axis=0)/scale,axis=1))]
        if arc[-1]>0:
            priority=[];rest=[];regions=set()
            for row in ordered:
                region=min(2,int(3*arc[row[3]]/arc[-1]))
                if region in regions:rest.append(row)
                else:
                    regions.add(region)
                    priority.append(row)
            # An entire region may lack a nearest-neighbour vote. In that
            # case offer its closest pair even if the source anchor repeats.
            for region in sorted({0,1,2}-regions):
                indices=np.flatnonzero(np.minimum(2,(3*arc/arc[-1]).astype(int))==region)
                if not len(indices) or not ordered:continue
                from scipy.spatial import cKDTree
                tree=cKDTree(np.asarray([paths[k][i]for _,k,i,_ in ordered])/scale)
                distances,anchors=tree.query(targets[indices]/scale)
                best=int(np.argmin(distances))
                _,key,i,_=ordered[int(anchors[best])]
                priority.append((float(distances[best]),key,i,int(indices[best])))
            for row in priority:
                dist,key,i,j=row
                point=tuple(paths[key][i])
                if (point,j) in seen:continue
                seen.add((point,j))
                chosen.append(point)
                yield key,i,j,dist
            # After a close approach fails, change the engagement point while
            # keeping carriage travel below one rail sampling interval.
            if ordered and len(chosen)<limit:
                points=np.asarray([paths[k][i]for _,k,i,_ in ordered])
                for fraction in (2./3.,1./3.,.5):
                    if len(chosen)>=limit:break
                    j=int(np.argmin(abs(arc-fraction*arc[-1])))
                    near=np.flatnonzero(abs(points[:,0]-targets[j,0])<=axis_resolution[0])
                    if not len(near):continue
                    d=np.linalg.norm((points[near]-targets[j])/scale,axis=1)
                    best=int(np.argmin(d))
                    _,key,i,_=ordered[int(near[best])]
                    point=tuple(paths[key][i])
                    if (point,j) in seen:continue
                    seen.add((point,j))
                    chosen.append(point)
                    yield key,i,j,float(d[best])
            ordered=rest
    for dist,key,i,j in ordered:
        if len(chosen)>=limit:break
        point=tuple(paths[key][i])
        if (point,j) in seen:continue
        seen.add((point,j))
        if any(np.linalg.norm(np.subtract(point,p)/spacing)<1. for p in chosen):
            reserve.append((key,i,j,dist))
            continue
        chosen.append(point)
        yield key,i,j,dist
    yield from reserve[:max(0,limit-len(chosen))]


def checked_air_bridge(anchor,target,*,reverse,subdivisions,planning_gap_m,
                       repair_gap_m,max_repairs=2,**opts):
    """Return a sampled static bridge only. The caller still checks the whole schedule."""
    live=opts['budget_available']
    left,right=(target,anchor) if reverse else (anchor,target)
    result=connect_air_frontier(left,right,planning_gap_m=planning_gap_m,**opts)
    if result['status']!='proposed':
        return dict(status=result['status'],q7=[],straight_steps=result['straight_steps'],
                    step_budget=result['step_budget'],remaining_scaled_distance=result['remaining_scaled_distance'])
    path=result['q7'][::-1] if reverse else result['q7']
    checked=[path[0]]
    repairs=[]
    samples=0
    def finish(status):
        return dict(status=status,q7=checked if status=='static_pass' else [],
                    repairs=repairs,samples=samples)
    for i,(x,y) in enumerate(zip(path,path[1:])):
        piece=[x,y]
        failed=set()
        for attempt in range(max_repairs+1):
            hits=[]
            for j,(a,b) in enumerate(zip(piece,piece[1:])):
                if not live():return finish('search_budget_pending')
                n=subdivisions(a,b)
                if n<2:raise ValueError('An interior sample is required')
                for k in range(n+1):
                    if not live():return finish('search_budget_pending')
                    s=k/n
                    q=np.asarray(a if k==0 else b if k==n else a+s*np.subtract(b,a))
                    samples+=1
                    if not opts['observe'](q)['valid']:
                        if k in (0,n) and (j+k//n in (0,len(piece)-1)):
                            return finish('endpoint_blocked')
                        hits.append(s if j==0 else 1-s)
            if not hits:
                checked.extend(piece[1:])
                break
            if attempt==max_repairs:return finish('interior_blocked')
            if attempt:failed.update(hits)
            patch=repair_air_chord(x,y,planning_gap_m=repair_gap_m,
                                   failed_fractions=sorted(failed),**opts)
            repairs.append(dict(edge=i,hits=len(hits),status=patch['status']))
            if patch['status']!='proposed':return finish(patch['status'])
            piece=patch['q7']
    return finish('static_pass')


def neighboring_entries(modes,curves,*,assigned,allowed,tip_at,max_gap_m):
    """Order endpoint pairs on this run's connected component, before assignment."""
    covered=set(assigned)
    for task,points in curves.items():
        if task in covered:continue
        pairs=[]
        for m in modes:
            if not (m.get('initial_component_connection_available') and m.get('body_self_verified')
                    and m.get('whole_process_reachable') and allowed(task,m)):continue
            for j in (0,-1):
                q=m['process']['q7'][j]
                tip=tip_at(m,q)
                for k in (0,-1):
                    gap=float(np.linalg.norm(np.subtract(tip,points[k])))
                    if gap<=max_gap_m:
                        pairs.append((gap,m['mode_id'],j,k))
        if pairs:yield task,sorted(pairs)


def follow_neighbor(points,start,endpoint,*,step_m,point_at,follow):
    """Walk from a nearby pose to either end, always emit the original gun-on order."""
    xyz=np.asarray(points,float)
    if endpoint not in (0,-1) or step_m<=0 or xyz.ndim!=2 or xyz.shape[1]!=3:
        raise ValueError('Expected endpoint, positive spacing and xyz points')
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    if arc[-1]<=0.:raise ValueError('Zero length curve')
    def line(a,b):
        count=max(1,int(np.ceil(np.linalg.norm(b-a)/step_m)))
        return np.arange(1,count+1)/count
    tip=np.asarray(point_at(start))
    goal=xyz[endpoint]
    transfer=follow(start,[(f,tip+f*(goal-tip)) for f in line(tip,goal)])
    def result(status,**extra):
        return dict(status=status,accepted=False,joint_verified=False,**extra)
    if transfer['status']!='nodes_checked':return result('transfer_'+transfer['status'])
    bridge=[list(start)]+[v['q'] for v in transfer['nodes']]
    indices=range(len(xyz)) if endpoint==0 else range(len(xyz)-1,-1,-1)
    targets=[]
    for i,j in zip(indices,indices[1:]):
        if arc[i]==arc[j]:continue
        for f in line(xyz[i],xyz[j]):
            targets.append((((1-f)*arc[i]+f*arc[j])/arc[-1],(1-f)*xyz[i]+f*xyz[j]))
    process=follow(bridge[-1],targets)
    if process['status']!='nodes_checked':return result('process_'+process['status'])
    nodes=[(float(arc[endpoint]/arc[-1]),bridge[-1])]+[(n['source_u'],n['q'])for n in process['nodes']]
    if endpoint==-1:nodes.reverse()
    return result('proposed',transfer_q7=bridge,source_u=[float(u) for u,q in nodes],
                  q7=[q for u,q in nodes],anchor_before_process=endpoint==0)


def continue_contact_interval(start,targets,*,bounds,motion_scale,model_radius,point_at,
                              gap_at,observe,diagnose,budget_available,position_tol_m,
                              planning_gap_m,max_updates=14,on_progress=None):
    """Continue one branch over ordered targets. Keep only locally observed planes.

    All callbacks are bound to the same scene, robot and outlet. Return
    node evidence only. Connecting edges and timing still require verification.
    """
    from scipy.optimize import least_squares
    limits=np.asarray(bounds,float)
    scale=np.asarray(motion_scale,float);radius=np.asarray(model_radius,float)
    q=np.asarray(start,float)
    if (scale.shape!=q.shape or radius.shape!=q.shape or limits.shape!=(len(q),2)
            or np.any(scale<=0.) or np.any(radius<=0.) or np.any(limits[:,0]>=limits[:,1])):
        raise ValueError('Expected ordered axis limits and positive local scales')
    bank=[];nodes=[]
    def result(status):
        return dict(status=status,nodes=nodes,accepted=False,dense_verification_complete=False)
    for progress,goal in targets:
        goal=np.asarray(goal,float)
        anchor=q.copy()
        bank=[m for m in bank if np.all(np.abs(anchor-m['reference_q7'])<radius)]
        def residual(x):
            separation=[min(0.,gap_at(m,x)-max(planning_gap_m,m['required_local_separation_m']))for m in bank]
            return np.r_[10.*(point_at(x)-goal),separation,.001*(x-anchor)/scale]
        for attempt in range(max_updates):
            if not budget_available():return result('search_budget_pending')
            q=least_squares(residual,q,bounds=limits.T,max_nfev=30).x
            if not budget_available():return result('search_budget_pending')
            witness=observe(q)
            error=float(np.linalg.norm(point_at(q)-goal))
            if witness['valid'] and error<=position_tol_m:
                nodes.append(dict(source_u=float(progress),q=q.tolist(),error_m=error,
                                  corrections=attempt,plane_count=len(bank),observation_id=witness.get('observation_id')))
                if on_progress is not None:on_progress(len(nodes))
                break
            if not budget_available():return result('search_budget_pending')
            if witness['valid']:return result('position_tolerance_exceeded')
            extra=diagnose(witness)
            if not extra:return result('contact_model_unavailable' if budget_available() else 'search_budget_pending')
            bank.extend(extra)
        else:return result('correction_limit')
    return result('nodes_checked' if nodes else 'empty_interval')


def extend_rebound_frontier(arm,curve,u,points,order,entry,traversal,states,*,bounds,
                             continuity,model,observe,contacts,budget_available):
    """Advance the two sides of a rechecked entry separately, in traversal order."""
    delta=np.r_[.1,np.full(len(bounds)-1,continuity)]
    scale=np.r_[.15,np.interp(np.linspace(0.,1.,len(bounds)-1),np.linspace(0.,1.,6),
                              [.2,.18,.4,.55,.6,.8])]
    recovered=[];reports=[]
    for stop in (entry+1,len(order)):
        if traversal>=stop:continue
        prior=entry if traversal==entry+1 else order[traversal-1]
        start=states[prior].copy()
        targets=[]
        for index in order[traversal:stop]:
            # Use a smaller projection step at the blocked end. Only original
            # sample nodes can enter the path and their edges still need review.
            if not reports and np.linalg.norm(points[index]-points[prior])>.0025:
                mid=float((u[prior]+u[index])*.5)
                targets.append((mid,curve.original(mid)))
            targets.append((float(u[index]),points[index]))
            prior=index
        result=continue_contact_interval(start,targets,bounds=bounds,motion_scale=scale,
            model_radius=model['model_radius'],point_at=lambda q:arm.process_point(q)[0],
            gap_at=model['model_value'],observe=observe,
            diagnose=lambda witness:contacts(witness,bounds).get('models',[]),
            budget_available=budget_available,position_tol_m=.0005,planning_gap_m=.002)
        reports.append(dict(status=result['status'],start_u=float(u[entry if traversal==entry+1 else order[traversal-1]]),
            samples=len(result['nodes']),corrections=sum(n['corrections']for n in result['nodes'])))
        for node in result['nodes']:
            index=order[traversal]
            if node['source_u']!=float(u[index]):continue
            q=np.asarray(node['q'])
            if np.any(abs(q-start)>delta+1.e-12):
                reports[-1]['status']='joint_step_limit'
                return recovered,reports
            recovered.append((index,q,node['error_m'],node['observation_id']))
            start=q;traversal+=1
        if traversal!=stop:break
    return recovered,reports
