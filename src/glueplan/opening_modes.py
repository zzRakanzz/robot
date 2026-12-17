"""Generate missing bead modes from the current station's openings and tool CAD."""
import numpy as np
from .tool_pose import tool_pose_seed
from .wrist_directions import screen_stroke, turn_strokes
from .route_recovery import recover_trip


def gun_tests(geo, centre, arm):
    """Cropped gun head broad phase and independent full CAD checks."""
    geo.ensure_body()
    m = geo.geometry_module
    g = geo.full_geometry
    fcl = m.fcl
    gun = next(part for part in g.parts if part.name == m.TOOL)
    def crop(vertices, faces, origin, radius):
        tri = vertices[faces]
        return tri[((tri.max(1)>=origin-radius)&(tri.min(1)<=origin+radius)).all(1)]
    def obj(tri):
        v, indices = np.unique(tri.reshape(-1,3), axis=0, return_inverse=True)
        return fcl.CollisionObject(m._bvh(np.ascontiguousarray(v,dtype=float),
            np.ascontiguousarray(indices.reshape(-1,3),dtype=np.int32)))
    tip = arm.physical_tip + arm.virtual_extension_m*arm.spray_axis
    head = crop(*gun.mesh,tip,.145)
    points=np.atleast_2d(centre)
    lo,hi=points.min(axis=0)-.235,points.max(axis=0)+.235
    indices = np.flatnonzero(((g._hi>=lo)&(g._lo<=hi)).all(1))
    parts = [crop(b.vertices,b.faces[b.face_ids],(lo+hi)/2,(hi-lo)/2)
             for b in (g.vehicle[i] for i in indices)]
    pair = None
    if len(head) and any(len(x) for x in parts):
        pair = obj(head), obj(np.concatenate(parts))
        req = fcl.CollisionRequest(num_max_contacts=1,enable_contact=False)
        dr = fcl.DistanceRequest(enable_nearest_points=False,enable_signed_distance=False)
    def local(T):
        if pair is None:
            return True
        x,y = pair
        x.setTransform(fcl.Transform(T[:3,:3].copy(),T[:3,3].copy()))
        return (not fcl.collide(x,y,req,fcl.CollisionResult())
                and fcl.distance(x,y,dr,fcl.DistanceResult())>=.001)
    def complete(T):
        for shift in (0.,-.001,.001):
            pose = T.copy()
            pose[1,3] -= shift
            d,_,status = geo.body.clearance(m.Pose((m._placed(gun,pose),)))
            if status!='separated' or d<.001:
                return False
            if not shift and d>=.0022:
                return True
        return True
    return local,complete


def trace_pose(arm,seed,points,R,free):
    pts = np.asarray(points,float)
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    if arc[-1]<=0:
        return None
    grid = np.unique(np.r_[arc,np.linspace(0.,arc[-1],max(10,1+int(np.ceil(arc[-1]/.008))))])
    states = []
    varying=np.ndim(R)==3
    if varying:
        from scipy.spatial.transform import Rotation
        delta=Rotation.from_matrix(R[-1]@R[0].T).as_rotvec()
    for u in grid:
        point = np.array([np.interp(u,arc,v) for v in pts.T])
        target_R=Rotation.from_rotvec(delta*(u/arc[-1])).as_matrix()@R[0] if varying else R
        seed = tool_pose_seed(arm,seed,point,target_R)
        if seed is None or not free(seed):
            return None
        states.append(seed.tolist())
    return dict(q7=states,source_u=(grid/arc[-1]).tolist())


def dry_indices(path):
    """Indices preserve the time of a repeated pose at different dry moves."""
    from .insertions import unassigned_park
    if unassigned_park(path):
        return np.array([0],dtype=int)
    times=np.asarray(path['time_s'])
    mask=np.zeros(len(times),bool)
    for e in path['events']:
        if e['phase'] in ('air','enter','exit'):
            mask|=(times>=e['start'])&(times<=e['end'])
    return np.flatnonzero(mask)


def dry_anchors(path):
    return np.asarray(path['q7'])[dry_indices(path)]


def timed_starts(choices,limits,tree,speeds):
    """Rank alternate wrist revolutions by minimum simultaneous axis travel time."""
    from math import tau
    options=[choices]
    for j in (4,6):
        base=np.concatenate(options)
        for angle in (-tau,tau):
            values=base[:,j]+angle
            shifted=base[(values>=limits[j,0])&(values<=limits[j,1])].copy()
            if len(shifted):
                shifted[:,j]+=angle
                options.append(shifted)
    all_q=np.concatenate(options)
    lower=tree.query(all_q/speeds,p=np.inf)[0]
    return all_q[np.argsort(lower,kind='stable')]


def rail_seeds(model, points, rotation, history, *, timed=None):
    """Rank starts with a common rail interval sample at every source point.

    Only used for proposals. The subsequent numerical trace may move the rail.
    """
    from scipy.spatial.transform import Rotation
    a=model.arm
    def solve(j,rails):
        R=rotation[j] if np.ndim(rotation)==3 else rotation
        native=R@a.mount[:3,:3].T
        axis=native@model.a0
        roll=float(Rotation.from_matrix(native@model.alignment(axis).as_matrix().T).as_rotvec()@axis)
        return model.solve(points[j],axis,roll,rails)
    rails=np.unique(np.linspace(*a.axis_bounds[0],17))
    choices=solve(0,rails)
    for j in range(len(points)-1,0,-1):
        if not len(choices):
            break
        ends=solve(j,np.unique(choices[:,0]))
        choices=choices[np.isin(choices[:,0],ends[:,0])]
    if not len(choices):
        return choices
    if timed is not None:
        return timed_starts(choices,a.axis_bounds,*timed)
    from scipy.spatial import cKDTree
    distances=cKDTree(history).query(choices)[0]
    return choices[np.argsort(distances,kind='stable')]


def _stroke_rounds(directions, deferred, covered, rounds):
    """Retry with wrist motion only if no full-arm trace survived."""
    for rank in range(rounds):
        yield rank, directions
    if covered or not rounds:
        return
    turns=[(d[2],tool,i,R) for tool,args in deferred
           for i,R,d in turn_strokes(*args)]
    if turns:
        for rank in range(rounds):
            yield rank, turns


def _approaches(points,plane,covered,arms,rounds):
    offset=plane-points[:,1]
    # If the first point lies on the centreline use the first lateral
    # displacement. A fully central stroke has no privileged side.
    lateral=offset[np.abs(offset)>1.e-9]
    dy=float(lateral[0]) if len(lateral) else 1.
    for side in (dy,-dy):
        if any(key not in covered and ((a.base_zero[1,3]-plane)*side>=0 or
                                      (not covered and rounds>4)) for key,a in arms.items()):
            yield side


def opening_modes(paths,curves,arms,geo,clearance,duration,plane,progress=None,rounds=6,
                  axis_speeds=None, completed=None, on_complete=None, partials=None, allowed_owners=None):
    """Only current-run seeds. Pass along-verified proposals back for air repair."""
    from analytic_spray_ik import AnalyticArm
    from scipy.spatial import cKDTree
    anchors={r:dry_anchors(p) for r,p in paths.items()}
    timed={}
    if axis_speeds is not None:
        speeds=np.asarray(axis_speeds,float)
        if speeds.shape!=(7,) or not np.isfinite(speeds).all() or np.any(speeds<=0):
            raise ValueError('Expected seven positive axis speeds')
        timed={r:(cKDTree(q/speeds),speeds) for r,q in anchors.items() if len(q)}
    models={}
    for key,a in arms.items():
        if a.joint_count!=6:
            continue
        try:
            model=AnalyticArm(a)
        except ValueError:
            continue
        if a.limits_rad[2,0]<=model.f_ang-model.u_ang:
            continue
        # Use the station's nozzle offset even when the standoff changes.
        tip=a.physical_tip+a.virtual_extension_m*a.spray_axis
        model.d=a.mount[:3,:3]@tip+a.mount[:3,3]-model.w
        models[key]=model
    def solve_side(task,pts,dy,covered):
        # Independent streams keep a stroke's trials invariant to unrelated
        # tasks and to the order in which other arms find their first hit.
        streams={key:np.random.default_rng(641) for key in arms}
        # A stroke on the other side may still lack a collision-free entry.
        # Only a success from this approach can suppress its wrist retries.
        side_hits=set()
        directions = []
        deferred = []
        for tool in sorted({t for _,t in arms}):
            arm = next(a for (r,t),a in arms.items() if t==tool)
            tests = gun_tests(geo,pts,arm)
            args=(arm,pts,[0.,dy,0.],[0.,0.,1.],*tests)
            fixed=list(screen_stroke(*args))
            if fixed:
                deferred.append((tool,args))
            for i,R,d in fixed or turn_strokes(*args):
                directions.append((d[2],tool,i,R))
        if progress:
            progress(dict(task=task,stage='gun_clear',count=len(directions),approach_y=int(np.sign(dy))))
        seeds={}
        for rank,batch in _stroke_rounds(directions,deferred,side_hits,rounds):
            if progress and rank==0 and batch is not directions:
                progress(dict(task=task,stage='arm_turn_retry',count=len(batch)))
            for _,t,i,R in sorted(batch,key=lambda v:-v[0]):
                for r,p in paths.items():
                    if allowed_owners is not None and r not in allowed_owners[task]:
                        continue
                    if (r,t) not in arms or (r,t) in covered:
                        continue
                    a = arms[r,t]
                    if rank<4 and (a.base_zero[1,3]-plane)*dy<0:
                        continue
                    lo,hi = np.asarray(a.axis_bounds).T
                    if not len(anchors[r]):
                        continue
                    pool = anchors[r][::15]
                    seed=None
                    if (r,t) in models and rank in (0,1,4):
                        if (r,t,i) not in seeds:
                            seeds[r,t,i]=iter(rail_seeds(models[r,t],pts,R,pool,timed=timed.get(r)))
                        from itertools import islice
                        for x in islice(seeds[r,t,i],4):
                            if clearance(r,t,x)>=.001:
                                seed=x
                                break
                    analytic=seed is not None
                    if seed is None and rank==0:
                        first=R[0] if np.ndim(R)==3 else R
                        def loss(q):
                            return (np.linalg.norm(a.process_point(q)[0]-pts[0])+
                                    .45*np.linalg.norm(a.tool(q)[:3,:3]-first))
                        seed = min(pool,key=loss)
                    elif seed is None and rank%2:
                        seed = streams[r,t].uniform(lo,hi)
                    elif seed is None and rank==2:
                        # Retain the registered launch seed on a busy arm.
                        # A large pool of air knots must not crowd it out.
                        seed = np.asarray(p['q7'][0],float)
                    elif seed is None:
                        seed = pool[streams[r,t].integers(len(pool))]
                    def check(x):
                        return clearance(r,t,np.asarray(x))
                    hint = trace_pose(a,seed,pts,R,lambda q:check(q)>=.001)
                    if hint is None:
                        continue
                    accepted = []
                    recover_trip(task,pts,p,a,dict(robot=r,tool=t),check,
                                 lambda x,y,g:duration(r,t,x,y,g),process_hint=hint,
                                 anchors=0,on_trace=accepted.append)
                    if accepted:
                        covered.add((r,t))
                        side_hits.add((r,t))
                        method='opening_rail' if analytic else 'opening'
                        if np.ndim(R)==3:
                            method+='_turn'
                        if progress:
                            progress(dict(task=task,stage='along_only',robot=r,tool=t,
                                          method=method,orientation=i,rank=rank))
                        yield dict(accepted[0],mode_id=f'opening/{task}/{r}/{t}/{i}/{rank}',
                                   method=method,rank=rank,orientation=i)

    for task,points in sorted(curves.items()):
        if completed and task in completed:
            row=completed[task]
            if progress:
                progress(dict(task=task,stage='opening_restored',count=len(row['modes'])))
            yield from row['modes']
            continue
        pts=np.asarray(points,float)
        covered=set()
        found=[]
        pool=(partials or {}).get(task,{})
        def priority(item):
            u=item['source_u']
            return (int(u[0]>0)+int(u[-1]<1),-item['span'])
        for partial in sorted(pool.values(),key=priority):
            from .branch_trace import extend_partial
            r,t=partial['robot'],partial['tool']
            if allowed_owners is not None and r not in allowed_owners[task]:
                continue
            a=arms[r,t]
            def check(q):return clearance(r,t,q)
            # First preserve the entire fragment. Near a blocked end, move
            # the seed inward and regenerate the omitted arc in source order.
            full=partial['source_u'][0]==0 and partial['source_u'][-1]==1
            for retreat in ((0,) if full else (0,3,8)):
                hint=extend_partial(a,pts,partial,check,overlap=retreat,seed_number=retreat)
                if not hint:continue
                verified=[]
                recover_trip(task,pts,paths[r],a,dict(robot=r,tool=t),check,
                             lambda x,y,g:duration(r,t,x,y,g),process_hint=hint,
                             anchors=0,on_trace=verified.append)
                if verified:
                    method='opening_refinement' if full else 'opening_extension'
                    mode=dict(verified[0],mode_id=f'extension/{task}/{r}/{t}',
                              method=method,retreat_nodes=retreat)
                    found.append(mode)
                    if progress:
                        progress(dict(task=task,stage='along_only',robot=r,tool=t,
                                      method=method,samples=mode['samples'],
                                      retreat_nodes=retreat))
                    yield mode
                    break
            if found:break
        for dy in _approaches(pts,plane,covered,arms,rounds):
            for mode in solve_side(task,pts,dy,covered):
                found.append(mode)
                yield mode
        if on_complete:
            on_complete('opening',task,dict(modes=found))
