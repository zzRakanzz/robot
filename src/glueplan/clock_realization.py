"""Floating-point time realization of a sampled joint coordination curve."""
import numpy as np
from .clock_margin import derivative

def realize(t, required_s, *, max_extension_s):
    """One common time per sample; move late only on representable clock values."""
    t=np.asarray(t,dtype=np.float64)
    required_s=np.asarray(required_s,dtype=np.float64)
    dt=np.diff(t)
    if (not np.isfinite(t).all() or not np.isfinite(required_s).all()
        or not np.isfinite(max_extension_s) or max_extension_s<0
        or required_s.shape!=dt.shape or np.any(dt<=0) or np.any(required_s<0)):
        raise ValueError('Invalid common clock')
    out=t.copy()
    for i in range(len(dt)):
        if t[i+1]-out[i]>=required_s[i] and t[i+1]>out[i]:
            continue
        end=out[i]+required_s[i]
        if end-out[i]<required_s[i] or end<=out[i]:
            end=np.nextafter(end,np.inf)
        out[i+1]=end
    if np.any(np.diff(out)<required_s) or np.max(out-t)>max_extension_s:
        raise ValueError('Schedule requires a new timing solution')
    return out

def speed_floor(arm, start, stop, speed, dt):
    # Reuse the bounded serial-chain acceleration in local progress coordinates.
    pivot=np.asarray(arm.pivots)
    tip=arm.mount[:3,:3]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)+arm.mount[:3,3]
    lengths=np.linalg.norm(np.diff(np.vstack([pivot,tip]),axis=0),axis=1)
    delta=stop-start
    omega=np.cumsum(abs(delta[:,1:])*np.linalg.norm(arm.axes,axis=1),axis=1)
    curvature=np.sum(lengths*omega**2,axis=1)
    v=np.asarray(speed,dtype=float)-1.1e-8
    if np.any(v<=0):raise ValueError('Invalid TCP cap')
    need=np.full(len(dt),np.inf)
    idx=np.arange(len(dt))
    for n in (1,8,64,512,2048):
        if not len(idx):break
        peak=np.zeros(len(idx))
        for i in range(n):
            peak=np.maximum(peak,derivative(arm,start[idx],delta[idx],(i+.5)/n))
        need[idx]=np.minimum(need[idx],(peak+curvature[idx]/(2*n))/v[idx])
        idx=idx[(need[idx]>dt[idx])&(peak<=dt[idx]*v[idx])]
    return need

def realize_clock(t,axes,tool,gun,arms,limits,*,max_extension_s):
    """Find the earliest representable timestamps at or after the proposal.

    Per-robot limits use axis_speeds, air_m_s, dispense_m_s. The resulting
    seconds must replace the input t on every arm and every bound event.
    """
    t=np.asarray(t,dtype=float)
    dt=np.diff(t)
    if len(t)<2 or not axes or not all(set(x)==set(axes) for x in (tool,gun,arms,limits)):
        raise ValueError('Incomplete fleet or timeline')
    need=np.zeros_like(dt)
    for r,q in axes.items():
        q=np.asarray(q,dtype=float)
        sy=np.asarray(tool[r]);active=np.asarray(gun[r],dtype=bool)
        lim=limits[r];v=np.asarray(lim['axis_speeds'],dtype=float)
        if (q.shape!=(len(t),len(v)) or sy.shape!=t.shape or active.shape!=t.shape
            or not np.isfinite(q).all() or not np.all(np.isfinite(v)&(v>0))):
            raise ValueError('Mismatched axes, states or velocity limits')
        speed=np.where(active[:-1],lim['dispense_m_s'],lim['air_m_s'])
        if not np.isfinite(speed).all() or np.any(speed<=0) or set(np.unique(sy))-set(arms[r]):
            raise ValueError('Unknown tool or invalid speed limit')
        delta=np.max(np.abs(np.diff(q,axis=0))/v,axis=1)
        need=np.maximum(need,delta*(1.+1.e-13))
        for idx,arm in arms[r].items():
            rows=np.flatnonzero((sy[:-1]==idx)&(delta>0))
            for j in range(0,len(rows),40000):
                k=rows[j:j+40000]
                need[k]=np.maximum(need[k],speed_floor(arm,q[k],q[k+1],speed[k],dt[k]))
    return realize(t,need,max_extension_s=max_extension_s)

