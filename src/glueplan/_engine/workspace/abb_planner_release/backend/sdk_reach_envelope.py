"""Necessary TCP reach on a fixed rail for a serial revolute arm.

Any point of each revolute axis is fixed under the corresponding rotation.
Consecutive such points therefore have invariant distances. Their sum bounds
the TCP radius, including the active nozzle's virtual extension. The result
can eliminate arm/tool choices, never certify reachability or collision freedom.
"""
from math import fsum
import numpy as np


def screen_processing_choices(choices,arm_for,robot,bounds,points,tolerance_m):
    """Filter whole-curve proposals only. A split segment gets its own points."""
    evidence={}
    for symbol in dict.fromkeys(c[3] for c in choices):
        model=rail_envelope(arm_for(robot,symbol))
        model['bounds_m']=list(map(float,bounds))
        row=point_rail_windows(model,points,tolerance_m=tolerance_m)
        row.pop('node_windows_m',None)
        evidence[symbol]=row
    return [c for c in choices if not evidence[c[3]]['excluded']],evidence


def _bounded_chain_radius(poles,axes,scales,limits):
    """Upper bound by partitioning the chain into disjoint singles and pairs.

    For two adjacent displacements a,b the only relative rotation is at
    their shared pole. Maximize a·R(theta)b over its physical angle interval.
    Any partition yields an upper bound, so the minimum remains an upper bound.
    """
    limits=np.asarray(limits,float)
    if (limits.shape!=(len(axes),2) or not np.isfinite(limits).all()
            or np.any(limits[:,0]>limits[:,1])):
        raise ValueError('Expected finite ordered joint limits in radians')
    edges=np.diff(poles,axis=0)
    best=[0.,float(np.linalg.norm(edges[0]))]
    for j in range(1,len(edges)):
        a,b=edges[j-1],edges[j]
        u=axes[j]
        lo,hi=limits[j]*scales[j]
        axial=float((a@u)*(b@u))
        x=float(a@b)-axial
        y=float(a@np.cross(u,b))
        angle=np.arctan2(y,x)
        peak=angle+2*np.pi*np.ceil((lo-angle)/(2*np.pi))
        projection=np.hypot(x,y) if peak<=hi else max(x*np.cos(t)+y*np.sin(t) for t in (lo,hi))
        squared=float(a@a+b@b+2*(axial+projection))
        guard=128*np.finfo(float).eps*max(1.,float(a@a+b@b))
        pair=np.sqrt(max(0.,squared)+guard)
        best.append(min(best[-1]+np.linalg.norm(b),best[-2]+pair))
    return float(best[-1])


def rail_envelope(arm):
    pivots=np.asarray(arm.pivots,float)
    axes=np.asarray(arm.axes,float)
    if not len(pivots) or pivots.shape!=axes.shape or axes.shape[1:]!=(3,):
        raise ValueError('Expected a registered serial chain')
    lengths=np.linalg.norm(axes,axis=1)
    if np.any(lengths==0):raise ValueError('Zero rotation axis')
    axes=axes/lengths[:,None]
    tip=arm.mount[:3,:3]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)+arm.mount[:3,3]
    poles=np.vstack((pivots,tip))
    # Move each pole only along its own axis. Reflect the adjacent segment
    # into a plane through that axis, minimizing its two lengths locally.
    for _ in range(6):
        for j in range(len(axes)-1,-1,-1):
            p=pivots[j];u=axes[j]
            right=poles[j+1]-p
            h=right@u
            if j==0:
                poles[j]=p+h*u
                continue
            left=poles[j-1]-p
            k=left@u
            a=np.linalg.norm(left-k*u);b=np.linalg.norm(right-h*u)
            poles[j]=p+u*((a*h+b*k)/(a+b) if a+b>1.e-14 else .5*(h+k))
    anchor=arm.base_zero[:3,:3]@poles[0]+arm.base_zero[:3,3]
    radius=fsum(np.linalg.norm(np.diff(poles,axis=0),axis=1))
    if getattr(arm,'limits_rad',None) is not None:
        radius=min(radius,_bounded_chain_radius(poles,axes,lengths,arm.limits_rad))
    rail=np.array([arm.rail_sign,0.,0.])
    if not np.isfinite([*anchor,radius,*rail,*arm.rail_bounds]).all() or not np.dot(rail,rail)>0:
        raise ValueError('Invalid rail or arm geometry')
    return dict(anchor_m=anchor.tolist(),axis=rail.tolist(),bounds_m=list(arm.rail_bounds),
                radius_m=radius,axis_poles_m=poles.tolist())


def point_rail_windows(model,points,*,tolerance_m):
    """Intersect each point's conservative E1 interval with the actual rail.

    Disjoint intervals at successive points require rail travel. They do not
    exclude a continuous path if every individual interval is non-empty.
    """
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all():
        raise ValueError('Finite source curve required')
    if not np.isfinite(tolerance_m) or tolerance_m<0:raise ValueError('Nonnegative tracking tolerance required')
    lo,hi=model['bounds_m']
    u=np.asarray(model['axis'],float)
    vv=float(u@u)
    if not np.isfinite(vv)or vv<=0 or lo>hi:raise ValueError('Invalid fixed rail')
    d=p-model['anchor_m']
    e=d@u/vv
    nearest=np.clip(e,lo,hi)
    distance=np.linalg.norm(d-nearest[:,None]*u,axis=1)
    radius=model['radius_m']+tolerance_m
    guard=1.e-9*max(1.,radius,float(distance.max()))
    limit=radius+guard
    idx=int(np.argmax(distance))
    row=dict(max_distance_m=float(distance[idx]),limiting_node=idx,nearest_e1_m=float(nearest[idx]),
             reach_margin_m=float(radius-distance[idx]),position_tolerance_m=tolerance_m,
             excluded=bool(distance[idx]>limit),geometric_verification=False)
    if row['excluded']:return row
    half=np.sqrt(np.maximum(0.,(limit**2-np.sum((d-e[:,None]*u)**2,axis=1))/vv))
    left=np.clip(e-half,lo,hi);right=np.clip(e+half,lo,hi)
    common=[float(left.max()),float(right.min())]
    # Minimum scalar travel to visit intervals in source order, free start.
    l,h=left[0],right[0];cost=0.
    for x,y in zip(left[1:],right[1:]):
        if x>h:cost+=x-h;l=h=x
        elif y<l:cost+=l-y;l=h=y
        else:l=max(l,x);h=min(h,y)
    row.update(node_windows_m=np.column_stack([left,right]).tolist(),
               common_e1_m=common if common[0]<=common[1]else None,
               travel_lower_bound_m=float(cost))
    return row

