"""Closed-gun extraction through an opening detected on the current body CAD."""
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def repeated_opening_contacts(checkpoint, robot, tool, scene):
    """Count distinct real contacts only in this mode's own saved search."""
    hits=set()
    for key in ('search_state','initial_side_search_state'):
        for row in ((checkpoint or {}).get(key) or {}).get('expansions',[]):
            proofs=[row.get('direct_to_initial_frontier'),*[a.get('proof') for a in row.get('actions',[])]]
            for proof in proofs:
                v=(proof or {}).get('witness') or {}
                pair=v.get('pair')
                if (v.get('valid') is False and v.get('robot_id')==robot and v.get('tool_symbol')==tool
                        and v.get('physical_scene')==scene and v.get('observation_id') is not None
                        and pair and (pair[0]=='LINK04' or pair[0].startswith('NOZZLE_')) and ':' in pair[1]):
                    hits.add((v.get('observation_file'),v['observation_id']))
    return len(hits)


def side_aperture(vertices, base, elbow, wrist):
    """Estimate the two jambs near the actual forearm crossing, for proposals only."""
    ymin=min(v[:,1].min() for v in vertices)
    ymax=max(v[:,1].max() for v in vertices)
    side=1. if base[1]>ymax else -1. if base[1]<ymin else 0.
    if not side or side*(elbow[1]-wrist[1])<=0:
        return None
    middle=(ymax+ymin)/2
    radius=(ymax-ymin)/2
    # Estimate the plane from both jambs at the height of the entering forearm.
    y=middle+side*radius*.8
    for _ in range(2):
        u=(y-elbow[1])/(wrist[1]-elbow[1])
        if u<-.2 or u>1.:return None
        x,_,z=elbow+u*(wrist-elbow)
        bands=[v[(np.abs(v[:,2]-z)<.015)&(side*(v[:,1]-middle)>.62*radius)]for v in vertices]
        band=np.vstack(bands)
        left=band[band[:,0]<x];right=band[band[:,0]>=x]
        if not len(left) or not len(right):return None
        a=left[np.argmax(left[:,0])];b=right[np.argmin(right[:,0])]
        if b[0]-a[0]<.18:return None
        y=float((a[1]+b[1])/2)
    return dict(center_x=float((a[0]+b[0])/2),y=y,width=float(b[0]-a[0]),height_z=float(z),side=side)


def end_opening(arm,start,vertices):
    """Longitudinal opening where the forearm passes beyond both side-window jambs."""
    chain=arm.transforms(start)
    base=chain[0][:3,3]
    def joint(i):return chain[i][:3,:3]@arm.pivots[i]+chain[i][:3,3]
    elbow,wrist=joint(3),joint(4)
    y0=min(v[:,1].min()for v in vertices)
    y1=max(v[:,1].max()for v in vertices)
    side=np.sign(base[1]-(y0+y1)/2)
    if y0<=base[1]<=y1 or side*(elbow[1]-wrist[1])<=0:return
    mid=(y0+y1)/2; radius=(y1-y0)/2
    ratio=(mid+.8*radius*side-elbow[1])/(wrist[1]-elbow[1])
    if not -.25<=ratio<=1:return
    x,_,z=elbow+ratio*(wrist-elbow)
    band=np.vstack([v[(np.abs(v[:,2]-z)<.015)&(side*(v[:,1]-mid)>.62*radius)]for v in vertices])
    if len(band)<2 or np.ptp(band[:,0])<.18:return
    sign=1 if x>band[:,0].max() else -1 if x<band[:,0].min() else 0
    if not sign or abs(arm.rail_sign)<1e-9:return
    outside=max(np.max(v[:,0]*sign)for v in vertices)
    lo,hi=arm.axis_bounds[0]
    final=np.clip((sign*(outside+.20)-arm.base_zero[0,3])/arm.rail_sign,lo,hi)
    if sign*(final-start[0])*arm.rail_sign<=0:return
    return dict(open_end=sign,end_rail=float(final),end_x=float(sign*outside),
                crossing_x=float(x),height_z=float(z),side=float(side))


def phased_opening(arm,start,level,side):
    """Delay wrist release if the tool swings farther into the body during lift."""
    def lateral(q):return -side*float(arm.process_point(q)[2][1])
    outer=max(lateral(start),lateral(level))
    if lateral(.5*(start+level))<=outer:return
    for alpha in (.8,.6):
        for fraction in (.25,0.):
            mid=start+(level-start)*alpha
            mid[4:]=start[4:]+(level[4:]-start[4:])*fraction
            if lateral(mid)<outer:
                yield mid


def outward_yaw(direction,current,lo,hi):
    """Maximize horizontal outward projection, breaking ties by joint travel."""
    target=math.atan2(direction[1],direction[0])
    turn=round((current-target)/math.tau)
    options=[float(np.clip(target+k*math.tau,lo,hi)) for k in (turn-1,turn,turn+1)]
    best=max(options,key=lambda x:(round(math.cos(x-target),12),-abs(x-current)))
    return best if math.cos(best-target)>1e-9 else None


def longitudinal_withdrawal(arm,start,park,vertices):
    gate=end_opening(arm,start,vertices)
    if gate is None:return
    lo,hi=arm.axis_bounds.T
    for pitch in (.10,.16,.22):
        for straight in (False,True):
            # Level the forearm, then slide out along the registered track.
            level=np.asarray(start,float).copy()
            if straight:
                local=arm.base_zero[:3,:3].T@np.array([0.,-gate['side'],0.])
                level[1]=np.arctan2(local[1],local[0])
            level[2:6]=[0.,pitch,0.,-pitch]
            end=level.copy();end[0]=gate['end_rail']
            # Aim outwards after sliding as far as the registered rail permits.
            turned=end.copy()
            local=arm.base_zero[:3,:3].T@np.array([gate['open_end'],0.,0.])
            yaw=outward_yaw(local,end[1],lo[1],hi[1])
            if yaw is None:continue
            turned[1]=yaw
            nodes=np.stack((start,level,end,turned,park))
            if np.any(nodes<lo)or np.any(nodes>hi):continue
            for mid in phased_opening(arm,start,level,gate['side']):
                yield dict(gate=gate,pitch=pitch,straight=straight,delayed_wrist=True,
                           q7=[start.tolist(),mid.tolist(),*nodes[1:].tolist()])
            yield dict(gate=gate,pitch=pitch,straight=straight,q7=nodes.tolist())


def pivot_paths(arm, start, park, vertices):
    """Generate rail/yaw curves. The supplied limits apply to every waypoint."""
    start=np.asarray(start,float);park=np.asarray(park,float)
    if (arm.joint_count!=6 or not vertices or
            not np.allclose(arm.axes,[[0,0,1],[0,1,0],[0,1,0],[1,0,0],[0,1,0],[1,0,0]])
            or not np.allclose(arm.base_zero[:3,2],[0,0,1])):
        return
    ts=arm.transforms(start)
    def pivot(i):return ts[i][:3,:3]@arm.pivots[i]+ts[i][:3,3]
    gate=side_aperture(vertices,ts[0][:3,3],pivot(3),pivot(4))
    if not gate:
        yield from longitudinal_withdrawal(arm,start,park,vertices)
        return
    side=gate['side'];center=gate['center_x']
    lower,upper=arm.axis_bounds.T
    p=arm.base_zero[:3,3]
    local=arm.base_zero[:3,:3].T@np.array([0.,-side,0.])
    straight=math.atan2(local[1],local[0])
    rail=(center-p[0])/arm.rail_sign
    # Project the opening centre onto the *registered* rail segment.
    # When it falls beyond the stop, compensate by initial yaw, never by
    # extending the rail or shifting the body or process target.
    anchor=float(np.clip(rail,lower[0],upper[0]))
    # Yaw towards the available travel, keeping the shaft near the aperture.
    reach=abs(p[1]-gate['y'])
    for turn in sorted((1,-1),key=lambda k:-abs((upper[0] if -side*k/arm.rail_sign>0 else lower[0])-rail)):
        # A segmented track may permit travel only towards the yaw stop.
        # Finish the withdrawal along the track before unwinding the first joint.
        sweep=min(math.pi/2,upper[1]-straight if turn>0 else straight-lower[1])
        if sweep<=0:continue
        offset=-side*turn*(anchor-rail)*arm.rail_sign
        if offset<0:continue
        limited=bool(sweep<math.pi/2)
        # Bias the pivot towards the outer skin for the overhanging tool.
        # The second family pivots on the two measured jambs themselves.
        variants=((0.,.10,.06,.8),(0.,.10,.06,1.),(-.08,.11,0.,1.),(.07,.10,.06,1.))
        # A yaw-limited withdrawal needs the full stroke. Start with the
        # centreline of the measured opening to leave room on both sides.
        if limited or offset>0:variants=(variants[2],variants[1],variants[3],variants[0])
        for shoulder,pitch,margin,scale in variants:
            depth=reach-margin*gate['width']
            if depth<=0:continue
            initial=math.atan2(offset,depth)
            if initial>=sweep:continue
            q=np.array([anchor,straight+turn*initial,shoulder,pitch-shoulder,0.,-pitch,round(start[6]/math.pi)*math.pi])
            if np.any(q<lower) or np.any(q>upper):continue
            radius=np.linalg.norm(arm.process_point(q)[0][:2]-arm.transforms(q)[0][:2,3])
            if radius<=depth:continue
            # Stop translating once yaw alone can finish extracting the tool.
            # The shorter stroke is a proposal; blocked variants get a wider arc.
            stroke=scale*math.sqrt(radius**2-depth**2)
            if stroke<=offset:continue
            nodes=[start.tolist(),q.tolist()]
            for theta in np.linspace(initial,sweep,math.ceil((sweep-initial)/(math.pi/60))+1)[1:]:
                t=q.copy()
                t[1]=np.clip(straight+turn*theta,lower[1],upper[1])
                travel=min(stroke,depth*math.tan(theta))
                t[0]=np.clip(rail-side*turn*travel/arm.rail_sign,lower[0],upper[0])
                nodes.append(t.tolist())
            if limited:
                # Reorient the wrist only once the physical outlet is outside.
                # This is a proposal. Every edge still requires CAD checks.
                if side*(arm.process_point(t)[2][1]-gate['y'])<=0:continue
                raised=t.copy()
                raised[0]=upper[0] if -side*turn/arm.rail_sign>0 else lower[0]
                raised[5]=np.clip(min(raised[5],-.34),lower[5],upper[5])
                if np.any(raised<lower) or np.any(raised>upper):continue
                aligned=raised.copy()
                aligned[1]=park[1]
                if not np.array_equal(t,raised):nodes.append(raised.tolist())
                if not np.array_equal(raised,aligned):nodes.append(aligned.tolist())
            nodes.append(park.tolist())
            yield dict(gate=gate,turn=turn,shoulder=shoulder,pitch=pitch,depth_m=depth,
                       proposed_sweep_m=stroke,yaw_sweep_rad=float(sweep),rail_end_return=limited,
                       initial_yaw_offset_rad=float(initial),q7=nodes)


def retract_before_turn(arm,path):
    """Offset the outlet along its negative spray axis before changing wrist angle."""
    from scipy.optimize import least_squares
    start,level=np.asarray(path['q7'][:2],float)
    _,axis,out=arm.process_point(start)
    out=np.asarray(out);axis=np.asarray(axis)
    finish=np.asarray(arm.process_point(level)[2])
    # Scale withdrawal to the actual outlet's deviation from its straight chord.
    swing=max(np.linalg.norm(arm.process_point(start+t*(level-start))[2]-
                             (out+t*(finish-out))) for t in np.linspace(0.,1.,17))
    if swing<.001:return
    orientation=arm.tool(start)[:3,:3]
    lower,upper=arm.axis_bounds.T
    free=upper>lower
    if not free.any():return
    for distance in (swing,2*swing):
        desired=out-axis*distance
        def residual(x):
            q=start.copy();q[free]=x
            return np.r_[arm.process_point(q)[2]-desired,
                         .15*(arm.tool(q)[:3,:3]-orientation).ravel(),.008*(q-start)]
        mid=start.copy()
        mid[free]=least_squares(residual,start[free],bounds=(lower[free],upper[free]),max_nfev=15).x
        if np.linalg.norm(arm.process_point(mid)[2]-desired)>.05*distance:continue
        yield dict(path,retraction_m=float(distance),q7=[path['q7'][0],mid.tolist(),*path['q7'][1:]])


def _samples(points,pitch):
    keys=np.floor(points/pitch).astype(np.int32);keys-=keys.min(0)
    _,i=np.unique(np.ravel_multi_index(keys.T,keys.max(0)+1),return_index=True)
    return points[i]

def _body_tree(body,low,high):
    cells=[]
    for b in body.vehicle:
        if np.any(b.lo>high)or np.any(b.hi<low):continue
        t=b.vertices[b.faces[b.face_ids]]
        t=t[np.all((t.max(1)>=low)&(t.min(1)<=high),axis=1)]
        if not len(t):continue
        p=np.concatenate((t.reshape(-1,3),t.mean(axis=1),((t+np.roll(t,1,axis=1))*.5).reshape(-1,3)))
        cells.append(_samples(p,.005))
    return cKDTree(_samples(np.vstack(cells),.005)) if cells else None

def _part_samples(part,pitch):
    v,f=part.mesh
    return _samples(np.vstack((v,v[f].mean(1))),pitch)

def _sweep(arm,group,q):
    """Batched world samples, joint axes and moment origins at the given joint positions."""
    n=len(q);R=np.broadcast_to(arm.base_zero[:3,:3],(n,3,3)).copy()
    p=np.broadcast_to(arm.base_zero[:3,3],(n,3)).copy();p[:,0]+=arm.rail_sign*q[:,0]
    local=Rotation.from_rotvec((q[:,1:,None]*arm.axes).reshape(-1,3)).as_matrix().reshape(n,6,3,3)
    axes=[];origins=[];chunks=[]
    for j,piv in enumerate(arm.pivots):
        axes.append(R@arm.axes[j]);origins.append(p+R@piv)
        R=R@local[:,j];p=origins[-1]-R@piv
        if j+1 in group:
            chunks.append((j+1,group[j+1]@R.transpose(0,2,1)+p[:,None]))
    return chunks,np.stack(axes,axis=1),np.stack(origins,axis=1)

def _band(arm,group,tree,s,e,*,refine,budget,lead=False):
    """Minimize joint variation and sampled surface proximity, fixing both endpoints."""
    n,margin,iterations=(9,.020,80) if refine else (8,.016,85)
    if lead:margin,iterations=(.021,80) if refine else (.023,115)
    base=np.linspace(s,e,n+1)
    x=base.copy()
    weights=np.array([1.,1.7,1.7,1.4,.24,.4,.14])
    def cost(z):
        if not budget():raise _BudgetSpent
        x[1:-1]=z.reshape(-1,7)
        delta=np.diff(x,axis=0)
        acc=np.diff(delta,axis=0)
        spring=.14*np.sum((acc*weights)**2)+.025*np.sum((delta*weights)**2)
        g=np.zeros_like(x)
        # Penalize loss of nominal forearm pitch wrt a direct joint connection.
        if refine or lead:
            deficit=np.minimum(0.,(x[:,2:4]-base[:,2:4]).sum(1)-(.003 if lead and refine else 0.))
            spring+=20*np.sum(deficit**2)
            g[:,2:4]+=40*deficit[:,None]
        f=.28*acc*(weights**2)
        g[:-2]+=f;g[1:-1]-=2*f;g[2:]+=f
        f=.05*delta*(weights**2)
        g[:-1]-=f;g[1:]+=f
        points=np.arange(1,n*2)/2.
        if refine or lead:points=np.r_[points,.125,.25,.75]
        left=np.floor(points).astype(int)
        f=(points-left)[:,None]
        q=x[left]*(1-f)+x[left+1]*f
        chunks,axes,pivs=_sweep(arm,group,q)
        grad=np.zeros_like(q)
        loss=0.
        for j,pts in chunks:
            dist,index=tree.query(pts,distance_upper_bound=margin)
            ii,jj=np.nonzero(dist<margin)
            if not len(ii):continue
            d=dist[ii,jj]
            v=pts[ii,jj]
            err=d-margin
            loss+=np.sum(err**2)
            forces=(v-tree.data[index[ii,jj]])*(2*err/np.maximum(1e-7,d))[:,None]
            F=np.zeros((len(q),3));M=np.zeros_like(F)
            np.add.at(F,ii,forces);np.add.at(M,ii,np.cross(v,forces))
            grad[:,0]+=arm.rail_sign*F[:,0]
            grad[:,1:j+1]+=np.sum((M[:,None]-np.cross(pivs[:,:j],F[:,None]))*axes[:,:j],axis=2)
        if refine or lead:
            np.add.at(g,left,(1-f)*grad);np.add.at(g,left+1,f*grad)
        else:
            g[:-1]+=.5*grad[::2];g[1:]+=.5*grad[::2];g[1:-1]+=grad[1::2]
        return spring+loss,g[1:-1].ravel()
    bounds=np.tile(arm.axis_bounds,(n-1,1))
    z=minimize(cost,x[1:-1].ravel(),bounds=bounds,jac=True,method='L-BFGS-B',options=dict(maxiter=iterations,ftol=1e-9))
    x[1:-1]=z.x.reshape(-1,7)
    return x,z.fun

class _BudgetSpent(Exception):
    pass


def _turn_profile(arm,body,start,level,budget,lead):
    mount=arm.mount
    parts={4:_part_samples(body.parts[4],.035),
           6:_part_samples(body.parts[-1],.016)@mount[:3,:3].T+mount[:3,3]}
    initial=_sweep(arm,parts,np.linspace(start,level,11))[0]
    cloud=np.vstack([part.reshape(-1,3) for _,part in initial])
    tree=_body_tree(body,cloud.min(0)-.18,cloud.max(0)+.18)
    if tree is None:return
    coarse,c0=_band(arm,parts,tree,start,level,refine=False,budget=budget,lead=lead)
    refined,c1=_band(arm,parts,tree,start,coarse[3],refine=True,budget=budget,lead=lead)
    return coarse,refined,float(c0),float(c1)


def clearance_turn(arm,path,body,budget,*,lead=False,bands=None):
    """Reuse only the optimized bend. The remaining slide and every CAD check are fresh."""
    if not budget():raise _BudgetSpent
    nodes=np.asarray(path['q7'],float)
    start,level=nodes[:2]
    profile=None
    if bands is not None:
        # The owning body model fixes the CAD. Exact inputs, without rounding.
        key=(lead,arm.rail_sign,*(np.asarray(x,dtype=float).tobytes() for x in
             (arm.base_zero,arm.mount,arm.axes,arm.pivots,arm.axis_bounds,nodes[:2])))
        profile=bands.get(key)
    if profile is None:
        profile=_turn_profile(arm,body,start,level,budget,lead)
        if profile is None:return
        if bands is not None:
            if len(bands)>=64:bands.pop(next(iter(bands)))
            bands[key]=profile
    coarse,refined,c0,c1=profile
    # Shift smoothly with the local opening width, within the registered rail.
    stroke=nodes[1:-1,0]-level[0]
    fraction=np.clip(np.abs(stroke)/path['proposed_sweep_m'],0,1)
    shift=np.sign(stroke)*fraction**2*(.05*path['gate']['width'])
    nodes[1:-1,0]=np.clip(nodes[1:-1,0]+shift,*arm.axis_bounds[0])
    proposal=np.vstack((refined,coarse[4:],nodes[2:]))
    # Lead the wrist swing with a bounded rail excursion. The carriage
    # returns to the optimized curve before reaching the opening.
    peak=0.
    if lead:
        window=len(refined)-3
        before=proposal[1:window,0].copy()
        offset=np.sign(stroke[-1])*.10*path['gate']['width']*np.sin(np.pi*np.arange(1,window)/window)
        proposal[1:window,0]=np.clip(before+offset,*arm.axis_bounds[0])
        peak=float(np.max(np.abs(proposal[1:window,0]-before)))
    return dict(path,q7=proposal.tolist(),surface_turn=True,rail_lead_peak_m=peak,
                sampled_cost=[float(c0),float(c1)],actual_rail_shift_m=float(np.max(np.abs(nodes[1:-1,0]-level[0]-stroke))))


def outlet_chord(arm,start,anchors):
    """Bend a joint-space transfer toward the chord of the physical outlet.

    Use the same outlet at both endpoints. Keep the wrist interpolation,
    correcting carriage, shoulder and elbow for the bow of the swept tool.
    This only proposes an air path. Every segment still needs a CAD check.
    """
    start=np.asarray(start,float)
    def point(q):return np.asarray(arm.process_point(q)[2],float)
    origin=point(start)
    candidates=[]
    for mode_id,q in anchors:
        q=np.asarray(q,float)
        if np.array_equal(q,start):continue
        endpoint=point(q)
        candidates.append((float(np.linalg.norm(origin-endpoint)),mode_id,q,endpoint))
    if not candidates:return
    gap,mode_id,goal,endpoint=min(candidates,key=lambda row:(row[0],row[1]))
    bow=float(np.linalg.norm(point((start+goal)*.5)-.5*(origin+endpoint)))
    if bow<.001 or gap>np.linalg.norm(origin-arm.base_zero[:3,3]):return
    # For a smooth arc, halving the chord reduces the local bow about fourfold.
    n=2**min(6,max(1,math.ceil(.5*math.log2(bow/.0003))))
    path=np.linspace(start,goal,n+1)
    axes=[0,2,3]
    probes=np.eye(len(start))[axes]*1e-5
    for j,x in enumerate(path[1:-1],1):
        t=j/n
        target=origin*(1-t)+endpoint*t
        for _ in range(4):
            current=point(x)
            jac=np.stack([(point(x+step)-current)/1e-5 for step in probes],axis=1)
            x[axes]+=np.linalg.lstsq(jac,target-current,rcond=1e-5)[0]
            if np.linalg.norm(current-target)<1e-5:break
        if np.linalg.norm(point(x)-target)>.001:return
    if not np.isfinite(path).all() or np.any(path<arm.axis_bounds[:,0]) or np.any(path>arm.axis_bounds[:,1]):return
    return dict(gate=dict(kind='connected_outlet_chord',anchor_mode_id=mode_id),
                outlet_gap_m=gap,initial_bow_m=bow,q7=path.tolist())


def folded_end_turn(arm,path,body,budget):
    """Delay outlet rotation, withdraw, then reduce reach before yawing home."""
    if not budget():raise _BudgetSpent
    start,mid,level,end,turned,park=np.asarray(path['q7'],float)
    lo,hi=arm.axis_bounds.T
    folded=turned.copy()
    folded[0]=hi[0] if path['gate']['open_end']*arm.rail_sign>0 else lo[0]
    folded[2]=.5*lo[2]
    folded[3]=np.clip(min(park[2]+park[3],.30)-folded[2],lo[3],hi[3])
    folded[5]=.9*lo[5]
    aligned=folded.copy()
    aligned[1]=park[1]
    if np.any(folded<lo) or np.any(folded>hi):return
    mount=arm.mount
    parts={4:_part_samples(body.parts[4],.035),
           6:_part_samples(body.parts[-1],.016)@mount[:3,:3].T+mount[:3,3]}
    initial=_sweep(arm,parts,np.linspace(mid,level,11))[0]
    cloud=np.vstack([v.reshape(-1,3) for _,v in initial])
    tree=_body_tree(body,cloud.min(0)-.18,cloud.max(0)+.18)
    if tree is None:return
    band,cost=_band(arm,parts,tree,mid,level,refine=False,budget=budget,lead=True)
    return dict(path,folded_return=True,surface_cost=float(cost),
                q7=np.vstack((start,band,end,turned,folded,aligned,park)).tolist())


def opening_visit(service, turn, cursor):
    """Alternate a nearly verified traversal and a long-running contact search."""
    if turn in ('opening_due','opening_probe','near_end'):return False
    if turn=='bridge_due' or cursor:return True
    return service>=5 and service%3==2 and turn!='near_end'


def next_opening_visit(service, turn, pivot):
    if near_end(pivot):
        if turn=='opening_due' or (service>=5 and service%3==2):
            return 'bridge_due'
        return 'near_end'
    if (turn=='bridge_due' and pivot and pivot.get('method')=='contact_bridge'
            and pivot.get('status')=='pending'):
        return 'opening_due'
    # A retained bridge cursor must not monopolize the component. Give
    # the aperture search a turn without promoting this mode over others.
    if (pivot and pivot.get('method')=='contact_bridge' and pivot.get('status')=='pending'
            and service>=6 and service%3==0 and pivot.get('trials')
            and not any(row['checked_edges'] for row in pivot['trials'])):
        return 'opening_probe'


def near_end(pivot):
    """Keep one extra visit for a mostly checked opening traversal."""
    if not pivot or pivot.get('status')!='pending' or pivot.get('method')=='contact_bridge':
        return False
    if not pivot.get('trials'):return False
    trial=pivot['trials'][-1]
    checked=trial['checked_edges']
    return checked>=2 and 1<=len(trial['q7'])-1-checked<=2


def withdrawal_prefixes(arm,start,budget):
    """Gun off. Preserve tool attitude while backing out of a narrow channel."""
    from scipy.optimize import least_squares
    q=np.asarray(start,float)
    _,axis,out=arm.process_point(q)
    normal=-np.asarray(axis,float)
    normal=normal/np.linalg.norm(normal)
    side=np.cross(normal,np.eye(3)[np.argmin(abs(normal))])
    side/=np.linalg.norm(side)
    ortho=np.cross(normal,side)
    orientation=arm.tool(q)[:3,:3]
    lower,upper=arm.axis_bounds.T
    free=upper>lower
    if not free.any():return
    for delta in (np.zeros(3),side,-side,ortho,-ortho):
        direction=(normal+delta)/np.linalg.norm(normal+delta)
        nodes=[q.tolist()]
        for n in range(1,13):
            if not budget():raise _BudgetSpent
            target=out+.01*n*direction
            def cost(y):
                x=q.copy();x[free]=y
                return np.r_[arm.process_point(x)[2]-target,
                    .12*(arm.tool(x)[:3,:3]-orientation).ravel(),.005*(x-q)]
            v=q.copy()
            v[free]=least_squares(cost,np.asarray(nodes[-1])[free],bounds=(lower[free],upper[free]),max_nfev=12).x
            if np.linalg.norm(arm.process_point(v)[2]-target)>.0005:break
            nodes.append(v.tolist())
        if len(nodes)>1:yield nodes


def fold_return_options(nodes,rail,stop,park_rail):
    """Try turning at the exit before travelling to the mechanical stop."""
    # End of the withdrawal, outward yaw, folded and aligned, then park.
    options=[(stop,nodes)]
    if abs(rail-park_rail)<abs(stop-park_rail) and abs(rail-stop)>1e-9:
        # Halve the remaining excursion after a rejected turn. Keep the
        # original stop as the last candidate even for a nonconvex opening.
        for step in range(4):
            location=stop+(rail-stop)*(.5**step)
            shorter=nodes.copy()
            shorter[-3:-1,0]=location
            options.insert(step,(location,shorter))
    for location,path in options:
        keep=np.r_[True,np.any(np.diff(path,axis=0)!=0,axis=1)]
        yield float(location),path[keep].tolist()


def linkage_tangent(arm,q,callbacks):
    """Estimate a local constant-clearance direction from a nearby self-contact.

    The probes are diagnostics only. Reject finite differences across changes
    of limiting pair or unresolved interpenetration.
    """
    lo,hi=arm.axis_bounds.T
    def sample(x):
        if np.any(x<lo) or np.any(x>hi):return {}
        if not callbacks.budget():raise _BudgetSpent
        obs=callbacks.observe(x.tolist())
        if obs.get('reason')=='budget_pending':raise _BudgetSpent
        return obs
    h=.0002
    for offset in (-.016,.016,-.032,.032):
        z=q.copy()
        z[3]+=offset
        center=sample(z)
        pair=center.get('limiting_self_parts')
        if not pair or not 0<center.get('self_lower_bound_m',0.)<.001:continue
        slopes=[]
        for axis in (2,3):
            d=np.zeros_like(q)
            d[axis]=h
            a,b=sample(z-d),sample(z+d)
            if any(s.get('limiting_self_parts')!=pair or
                   not 0<s.get('self_lower_bound_m',0.)<.001 for s in (a,b)):break
            slopes.append((b['self_lower_bound_m']-a['self_lower_bound_m'])/(2*h))
        if len(slopes)==2 and min(map(abs,slopes))>1.e-5:
            return np.array(slopes)/max(map(abs,slopes))
    return np.zeros(2)


def coupled_withdrawals(arm,start,gate,callbacks):
    """Generate a gun-off pullback in the opening frame, stopping at the first obstruction."""
    from scipy.optimize import least_squares
    q=np.asarray(start,float)
    lo,hi=arm.axis_bounds.T
    travel=gate['end_rail']-q[0]
    if not travel or np.any(lo>=hi):return
    # Search directions use the opening and the arm side, never a task identifier.
    out=arm.process_point(q)[2]
    reach=min(.32,abs(travel))
    step=reach/20.
    shift=np.sign(travel)*step
    direction=np.array([-gate['open_end']*.09,gate['side']*.33,.14])/.32
    normal=linkage_tangent(arm,q,callbacks)
    prefix=[q.tolist()]
    for n in range(1,21):
        if not callbacks.budget():raise _BudgetSpent
        target=out+n*step*direction
        def residual(x):
            delta=x-q
            # Penalize motion across the local clearance contour.
            return np.r_[arm.process_point(x)[2]-target,.008*delta,.008*delta[1],
                       .1*(delta[0]-shift*n),2.*(normal@delta[2:4])]
        x=least_squares(residual,prefix[-1],bounds=(lo,hi),max_nfev=24).x
        obs=callbacks.observe(x.tolist())
        if obs.get('reason')=='budget_pending':raise _BudgetSpent
        if not obs['valid']:break
        prefix.append(x.tolist())
    if len(prefix)<2:return
    last=np.asarray(prefix[-1])
    for angle in (.15,.30):
        choices=[]
        for sign in (-1.,1.):
            v=last.copy();v[5]+=angle*sign
            if lo[5]<=v[5]<=hi[5]:
                choices.append((arm.process_point(v)[2][2],v))
        if choices:
            yield prefix+[max(choices,key=lambda item:item[0])[1].tolist()]


def earlier_lifts(prefix):
    """Change the start of rail translation while keeping the same wrist motion."""
    yield prefix
    n=len(prefix)-2
    if n<2:return
    lift=np.asarray(prefix[-1])-prefix[-2]
    for k in dict.fromkeys((round(n*.75),round(n*.5))):
        if 0<k<n:
            yield prefix[:k+1]+[(np.asarray(prefix[k])+lift).tolist()]


def folded_withdrawals(arm,start,park,vertices,budget,*,callbacks=None):
    """Withdraw before yawing, then fold beyond the workpiece for the return."""
    if not vertices or arm.joint_count!=6 or not arm.rail_sign:return
    start=np.asarray(start,float);park=np.asarray(park,float)
    chain=arm.transforms(start)
    elbow=chain[3][:3,:3]@arm.pivots[3]+chain[3][:3,3]
    bounds=[min(v[:,0].min()for v in vertices),max(v[:,0].max()for v in vertices)]
    length=bounds[1]-bounds[0]
    if length<=0:return
    gate=end_opening(arm,start,vertices)
    end=gate['open_end'] if gate else (1 if elbow[0]>sum(bounds)*.5 else -1)
    extremum=bounds[int(end>0)]
    if not gate and end*(extremum-elbow[0])>length*.25:return
    lo,hi=arm.axis_bounds.T
    stop=hi[0] if end*arm.rail_sign>0 else lo[0]
    if end*(arm.base_zero[0,3]+arm.rail_sign*stop-extremum)<=0:return
    rail=gate['end_rail'] if gate else stop
    direction=arm.base_zero[:3,:3].T@np.array([end,0.,0.])
    yaw=outward_yaw(direction,start[1],lo[1],hi[1])
    if yaw is None:return
    if callbacks is not None:
        if not gate or 'side' not in gate:return
        prefixes=(option for path in coupled_withdrawals(arm,start,gate,callbacks)
                  for option in earlier_lifts(path))
    else:
        prefixes=withdrawal_prefixes(arm,start,budget)
    for prefix in prefixes:
        shifted=np.array(prefix[-1]);shifted[0]=rail
        outward=shifted.copy();outward[1]=yaw
        folded=park.copy()
        folded[0]=stop;folded[1]=yaw
        folded[2]=.5*lo[2]
        folded[3]=np.clip(min(park[2]+park[3],.30)-folded[2],lo[3],hi[3])
        folded[5]=.9*lo[5]
        aligned=folded.copy();aligned[1]=park[1]
        nodes=np.vstack((prefix,shifted,outward,folded,aligned,park))
        if np.any(nodes<lo) or np.any(nodes>hi):continue
        for turn,path in fold_return_options(nodes,rail,stop,park[0]):
            yield dict(gate=dict(kind='folded_withdrawal',open_end=end,end_rail=float(rail)),
                       withdrawal_steps=len(prefix)-1-int(callbacks is not None),
                       wrist_lift_steps=int(callbacks is not None),folded_return=True,turn_rail_m=turn,
                       coupled_pullback=callbacks is not None,short_turn=bool(turn!=stop),q7=path)


def withdrawal_rejoins(arm,start,exits,budget):
    """Join a checked withdrawal before wrist lift, with or without an axial retreat."""
    from itertools import chain
    for prefix in chain(withdrawal_prefixes(arm,start,budget),[[list(start)]]):
        x=np.asarray(prefix[-1])
        costs=np.ptp(arm.axis_bounds,axis=1)
        costs[costs==0.]=1.
        for goal in sorted(exits,key=lambda q:np.linalg.norm((x-q)/costs)):
            if len(prefix)==1 and np.array_equal(goal,x):continue
            nodes=prefix if np.array_equal(goal,x) else [*prefix,list(goal)]
            yield dict(gate=dict(kind='withdrawal_rejoin'),withdrawal_steps=len(prefix)-1,q7=nodes)


def rail_bows(arm,trials,callbacks):
    """Move only the carriage on a rejected air path. Never move either endpoint."""
    lo,hi=arm.axis_bounds[0]
    if hi<=lo:return
    options=[]
    for t in trials:
        hit=t.get('failure') or {}
        pair=hit.get('pair') or ()
        if len(pair)!=2 or ':' not in pair[1] or 'q7' not in hit:continue
        nodes=np.asarray(t['q7'],float)
        matches=np.flatnonzero(np.all(nodes[1:-1]==hit['q7'],axis=1))
        if len(matches):
            options.append((np.abs(np.diff(nodes[:,0])).sum(),nodes,int(matches[0])+1,t))
    if not options:return
    _,nodes,j,original=min(options,key=lambda item:item[0])
    # Two smooth ramps meet at the obstructed posture. Limit peak travel
    # by both the local stroke and the actual remaining rail on every node.
    weight=np.r_[np.linspace(0.,1.,j+1),np.linspace(1.,0.,len(nodes)-j)[1:]]
    weight=weight*weight*(3.-2.*weight)
    interior=weight[1:-1]
    for sign in (1.,-1.):
        room=hi-nodes[1:-1,0] if sign>0 else nodes[1:-1,0]-lo
        peak=min((hi-lo)/16.,float(np.min(room/interior)))
        if peak<=0:continue
        for factor in (.125,.25,.5,1.):
            if not callbacks.budget():raise _BudgetSpent
            shifted=nodes.copy()
            delta=sign*peak*factor
            shifted[1:-1,0]+=delta*interior
            if np.any(shifted[:,0]<lo) or np.any(shifted[:,0]>hi):continue
            obs=callbacks.observe(shifted[j].tolist())
            if obs.get('reason')=='budget_pending':raise _BudgetSpent
            if obs['valid']:
                yield dict(gate=original['gate'],q7=shifted.tolist(),rail_bow_m=delta,
                           obstruction_index=j,turn_trigger=original['failure']['pair'][0])


def verify_pivot(arm, start, park, vertices, callbacks, *, body=None, anchors=(),exits=(),turn_bands=None):
    """Advance through real sampled edges only. Existing exact receipts support resumption."""
    trials=[]
    def proposals():
        if exits and arm.joint_count==6:
            try:
                yield from withdrawal_rejoins(arm,start,exits,callbacks.budget)
            except _BudgetSpent:
                yield None
                return
        # A detected end opening can lead directly to park even when this
        # is the first task and the connected process-anchor set is empty.
        if body is not None and vertices and (anchors or
                (arm.joint_count==6 and end_opening(arm,start,vertices))):
            try:
                yield from folded_withdrawals(arm,start,park,vertices,callbacks.budget)
                if any(t.get('folded_return') and t.get('failure') for t in trials):
                    yield from folded_withdrawals(arm,start,park,vertices,callbacks.budget,callbacks=callbacks)
            except _BudgetSpent:
                yield None
                return
        if anchors and arm.joint_count==6:
            chord=outlet_chord(arm,start,anchors)
            if chord is not None:yield chord
        blocked=[]
        folded_attempted=False
        for path in pivot_paths(arm,start,park,vertices):
            if (not folded_attempted and body is not None and path.get('delayed_wrist')
                    and 'open_end' in path['gate']
                    and abs(path['q7'][-2][1]-park[1])>math.pi):
                folded_attempted=True
                try:
                    folded=folded_end_turn(arm,path,body,callbacks.budget)
                except _BudgetSpent:
                    yield None
                    return
                if folded is not None:yield folded
            yield path
            trial=trials[-1]
            pair=(trial.get('failure')or{}).get('pair')
            if trial.get('failed_edge')==0 and pair and ':' in pair[1]:
                nozzle=pair[0].startswith('NOZZLE_')
                if (nozzle or pair[0]=='LINK04') and 'proposed_sweep_m' in path:
                    # The surface optimizer models both forearm and outlet.
                    blocked.append(dict(path,turn_trigger=pair[0]))
                if nozzle:
                    yield from retract_before_turn(arm,path)
        if body is not None and blocked:
            path=min(blocked,key=lambda candidate:candidate['proposed_sweep_m'])
            large_roll=abs(path['q7'][0][4]-path['q7'][1][4])>math.pi/2
            for lead in (large_roll,not large_roll):
                try:
                    alternate=clearance_turn(arm,path,body,callbacks.budget,lead=lead,bands=turn_bands)
                except _BudgetSpent:
                    yield None
                    return
                if alternate is not None:yield alternate
        # Only after a witnessed obstruction. The retraction and its connector
        # are a single proposal; a clear prefix alone never establishes a route.
        if (anchors and body is not None and arm.joint_count==6 and
                any((t.get('failure')or{}).get('pair') for t in trials)):
            try:
                for prefix in withdrawal_prefixes(arm,start,callbacks.budget):
                    chord=outlet_chord(arm,prefix[-1],anchors)
                    if chord is not None:
                        yield dict(chord,q7=prefix[:-1]+chord['q7'],withdrawal_steps=len(prefix)-1)
            except _BudgetSpent:
                yield None
        if body is not None and trials and not any(t['checked_edges'] for t in trials):
            try:
                yield from rail_bows(arm,trials,callbacks)
            except _BudgetSpent:
                yield None
    for path in proposals():
        if path is None:return dict(status='pending',trials=trials)
        nodes=path['q7']
        trial=dict(path,checked_edges=0)
        trials.append(trial)
        # The long slide after lifting the wrist may intersect a window pillar
        # between two clear endpoints. Reject this before certifying the prefix.
        if (path.get('coupled_pullback') or path.get('folded_return')) and 'wrist_lift_steps' in path and 'withdrawal_steps' in path:
            k=path['withdrawal_steps']+path['wrist_lift_steps']
            if k+1<len(nodes) and np.array_equal(nodes[k][1:],nodes[k+1][1:]):
                a,b=np.asarray(nodes[k:k+2])
                intervals=math.ceil(abs(b[0]-a[0])/.05)
                # Plain withdrawals also slide at fixed joint angles. Probe
                # dyadic fractions first, matching the dense edge bisection.
                early=(.5,.25,.75) if intervals>=4 else ()
                for u in dict.fromkeys((*early,*(j/intervals for j in range(1,intervals)))):
                    row=callbacks.observe((a+(b-a)*u).tolist())
                    if row.get('reason')=='budget_pending':
                        return dict(status='pending',trials=trials)
                    if not row['valid']:
                        trial.update(failure=row,blocked_slide_fraction=u)
                        break
                if 'failure' in trial:continue
        if path.get('short_turn') and len(nodes)>=4:
            # Reject a blocked swivel before spending the dense check on
            # the unchanged withdrawal. A clear probe admits no edge.
            a,b=np.asarray(nodes[-3:-1])
            for u in (.5,.4,.6,.3,.7,.2,.8,.1,.9):
                row=callbacks.observe((a*(1-u)+b*u).tolist())
                if not row['valid']:
                    if row.get('reason')=='budget_pending':
                        return dict(status='pending',trials=trials)
                    trial.update(failure=row,blocked_swivel_fraction=u)
                    break
            if 'failure' in trial:continue
        if path.get('gate',{}).get('kind')=='withdrawal_rejoin':
            a,b=np.asarray(nodes[-2:])
            for u in (.5,.9,.1,.75,.25):
                row=callbacks.observe((a*(1-u)+b*u).tolist())
                if not row['valid']:
                    if row.get('reason')=='budget_pending':
                        return dict(status='pending',trials=trials)
                    trial['failure']=row
                    break
            if 'failure'in trial:continue
        # Test the near-tangent part of the sweep before spending the dense budget.
        for q in reversed(nodes[1:-1]):
            row=callbacks.observe(q)
            if not row['valid']:
                if row.get('reason')=='budget_pending':
                    return dict(status='pending',trials=trials)
                trial['failure']=row
                break
        else:
            for a,b in zip(nodes,nodes[1:]):
                proof=callbacks.edge_check(a,b)
                if not proof['valid']:
                    if proof.get('reason')=='budget_pending':
                        return dict(status='pending',trials=trials)
                    trial['failed_edge']=trial['checked_edges']
                    trial['failure']=proof.get('confirmed_collision_witness') or proof.get('witness')
                    break
                trial['checked_edges']+=1
            else:
                return dict(status='checked',trials=trials)
    return dict(status='exhausted',trials=trials)

