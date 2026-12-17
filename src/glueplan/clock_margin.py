"""Shared-clock changes on linear axis interpolation intervals."""
import numpy as np
from scipy.spatial.transform import Rotation
def edge_bound(arm, qa, qb):
    # Arc speed in original progress units, uniformly bounded by
    # norm(chord) + 1/2 * sup norm(d2 position/d progress2).
    piv=np.asarray(arm.pivots);axes=np.asarray(arm.axes)
    tcp=arm.mount[:3,:3]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)+arm.mount[:3,3]
    lengths=np.linalg.norm(np.diff(np.vstack([piv,tcp]),axis=0),axis=1)
    travel=np.cumsum(np.abs(qb[:,1:]-qa[:,1:])*np.linalg.norm(axes,axis=1),axis=1)
    bound=np.sum(lengths*travel**2,axis=1)
    def fk(q):
        p=tcp
        for j in range(len(axes)-1,-1,-1):
            p=piv[j]+Rotation.from_rotvec(q[:,j+1,None]*axes[j]).apply(p-piv[j])
        p=p@arm.base_zero[:3,:3].T
        p[:,0]+=arm.rail_sign*q[:,0]
        return p
    return np.linalg.norm(fk(qb)-fk(qa),axis=1)+bound*.5+1e-12
def needs(arms,q,symbol,axis_limit,tcp_limit):
    l=np.maximum.reduce(abs(np.diff(q,axis=0))/axis_limit,axis=1)
    d=np.zeros_like(l)
    for key in np.unique(symbol):
        active=np.flatnonzero((symbol[:-1]==key) & (l>0))
        for i in range(0,len(active),20000):
            k=active[i:i+20000]
            d[k]=np.maximum(d[k],edge_bound(arms[key],q[k],q[k+1])/tcp_limit)
    if not np.all(np.isfinite(l+d)):raise ValueError('invalid trajectory')
    return l,d


def balance_rail_transfer(q, seconds, symbols, arms, air_limit, bounds, *,
                          fractions=(1., .6, .3, .1)):
    """Cancel matched positive and negative rail increments on a gun-off leg.

    Pass a speed-checked leg, including its two endpoints. Arm geometry uses
    the first coordinate as a linear rail. Only intervals whose fixed-rail
    tool speed bound fits the original time are eligible. Interpolating the
    rail contribution preserves the speed bound by convexity. New positions
    still require static and simultaneous clearance checks.
    """
    q = np.asarray(q, dtype=float)
    seconds = np.asarray(seconds, dtype=float)
    symbols = np.asarray(symbols)
    weights = np.asarray(fractions, dtype=float)
    if (q.ndim != 2 or not q.shape[1] or len(q) < 2 or
            seconds.shape != (len(q),) or symbols.shape != seconds.shape or
            not np.isfinite(seconds).all() or not np.all(np.diff(seconds) > 0.)
            or not np.isfinite(q).all() or not 0 < air_limit < np.inf):
        raise ValueError("Invalid air trajectory")
    lo, hi = bounds
    if (not np.isfinite([lo, hi]).all() or q[:, 0].min() < lo or q[:, 0].max() > hi
            or weights.ndim != 1 or not np.all((weights > 0) & (weights <= 1))):
        raise ValueError("Invalid rail interval or reduction fraction")
    delta = np.diff(q[:, 0])
    dt = np.diff(seconds)
    eligible = (np.abs(delta) > 1.e-10) & (dt > 1.e-7)
    for key in np.unique(symbols[:-1][eligible]):
        k = np.flatnonzero(eligible & (symbols[:-1] == key))
        end = q[k + 1].copy()
        end[:, 0] = q[k, 0]
        fixed = edge_bound(arms[key], q[k], end)
        eligible[k] = fixed <= air_limit * dt[k]
    positive = eligible & (delta > 0)
    negative = eligible & (delta < 0)
    up, down = delta[positive].sum(), -delta[negative].sum()
    match = min(up, down)
    if match < 1.e-8:
        return
    removed = np.zeros_like(delta)
    removed[positive] = delta[positive] * (match / up)
    removed[negative] = delta[negative] * (match / down)
    offset = np.r_[0., np.cumsum(removed)]
    offset[np.flatnonzero(eligible)[-1] + 1:] = 0.
    for weight in np.unique(weights)[::-1]:
        rail = q[:, 0] - weight * offset
        if np.min(rail) < lo or np.max(rail) > hi:
            continue
        yield dict(rail=rail, fraction=float(weight),
                   saved_m=float(np.abs(delta).sum() - np.abs(np.diff(rail)).sum()),
                   accepted=False, joint_verified=False)
def repair_rail_excursion(q, seconds, symbols, arms, air_limit, bounds, verify, *,
                          fractions=(1., .4, .15), minimum_m=.05, budget=12,
                          pinned=()):
    """Repair one closed-gun transfer using failed motion indices as anchors.

    verify(axes, first, last) receives a complete trial transfer and inclusive
    indices in this transfer. Return (passed, witness_index), with None when
    failure cannot be localized. Search stops at the first locally clear
    change; the full station clock still needs qualification.
    """
    q = np.asarray(q, dtype=float)
    seconds = np.asarray(seconds, dtype=float)
    symbols = np.asarray(symbols)
    if (q.ndim != 2 or not q.shape[1] or len(q) < 2 or
            seconds.shape != (len(q),) or symbols.shape != seconds.shape or
            not np.isfinite(q).all() or not np.isfinite(seconds).all() or
            np.any(np.diff(seconds) <= 0) or not np.isfinite(minimum_m) or
            minimum_m < 0 or not isinstance(budget, int) or budget < 1):
        raise ValueError("Invalid transfer or search budget")
    rail = q[:, 0]
    if np.any(rail < bounds[0]) or np.any(rail > bounds[1]):
        raise ValueError("Transfer crosses rail interval")
    anchors = {0, len(q)-1}
    for index in pinned:
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(q):
            raise ValueError("Invalid anchor")
        anchors.add(int(index))
    def excess(i, j):
        return np.abs(np.diff(rail[i:j+1])).sum() - abs(rail[j] - rail[i])
    ordered = sorted(anchors)
    pockets = list(zip(ordered, ordered[1:]))
    calls = 0
    while pockets and calls < budget:
        left, right = max(pockets, key=lambda p: excess(*p))
        pockets.remove((left, right))
        if excess(left, right) < minimum_m:
            break
        cut = slice(left, right+1)
        witness = None
        for item in balance_rail_transfer(q[cut], seconds[cut], symbols[cut],
                                          arms, air_limit, bounds, fractions=fractions):
            if item["saved_m"] < minimum_m or calls >= budget:
                break
            trial = q.copy()
            trial[cut, 0] = item["rail"]
            passed, point = verify(trial, left, right)
            calls += 1
            if passed:
                return dict(axes=trial, start=left, end=right, checks=calls,
                            pinned=sorted(anchors), fraction=item["fraction"],
                            saved_m=item["saved_m"], accepted=False, joint_verified=False)
            if point is not None:
                if not isinstance(point, (int, np.integer)) or not left <= point <= right:
                    raise ValueError("Failure outside proposed transfer")
                if left < point < right:
                    witness = int(point)
        if witness is not None:
            anchors.add(witness)
            pockets.extend(((left, witness), (witness, right)))
    return None


def derivative(arm,qa,delta,s):
    piv=np.asarray(arm.pivots);axes=np.asarray(arm.axes)
    p=arm.mount[:3,:3]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)+arm.mount[:3,3]
    v=np.zeros((len(qa),3))
    angles=qa[:,1:]+delta[:,1:]*s
    for j in range(len(axes)-1,-1,-1):
        rot=Rotation.from_rotvec(angles[:,j,None]*axes[j])
        armvec=rot.apply(p-piv[j])
        v=rot.apply(v)+np.cross(axes[j]*delta[:,j+1,None],armvec)
        p=piv[j]+armvec
    v=v@arm.base_zero[:3,:3].T
    v[:,0]+=arm.rail_sign*delta[:,0]
    return np.linalg.norm(v,axis=1)

def tighten(arm,qa,qb,dt,ratio=1.0,parts=8):
    piv=np.asarray(arm.pivots);axes=np.asarray(arm.axes)
    terminal=arm.mount[:3,:3]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)+arm.mount[:3,3]
    lens=np.linalg.norm(np.diff(np.vstack([piv,terminal]),axis=0),axis=1)
    delta=qb-qa
    theta=np.cumsum(np.abs(delta[:,1:])*np.linalg.norm(axes,axis=1),axis=1)
    K=np.sum(lens*theta**2,axis=1)
    lower=np.zeros(len(dt))
    for j in range(parts):
        lower=np.maximum(lower,derivative(arm,qa,delta,(j+.5)/parts))
    return lower/ratio,(lower+K/(2*parts)+1.e-12)/ratio
def smooth(T,minimum,locked,*,no_acceleration=None,rate=1.5,gain=1.5):
    if rate<=0 or not np.isfinite(rate)or not np.isfinite(gain)or gain<1:
        raise ValueError('Bad rate or maximum speedup')
    dt=np.diff(T)
    if not np.all(dt>0) or np.any(minimum<0) or not np.isfinite(minimum).all():
        raise ValueError('Bad input time law')
    cap=np.maximum(0.,np.minimum(1-1/gain,1-(minimum*1.003+1.e-9)/dt))
    # Do not turn a redundant sub-microsecond sample into a braking point.
    tiny=dt<1.e-7
    cap[tiny]=1-1/gain
    need=minimum>dt+1.e-10
    if np.any(need&locked):raise ValueError('Required slowdown overlaps protected process')
    cap[locked]=0.
    cap[need]=1-(minimum[need]*1.003+1.e-9)/dt[need]
    if no_acceleration is not None:cap[no_acceleration]=np.minimum(cap[no_acceleration],0.)
    cap[[0,-1]]=np.minimum(cap[[0,-1]],0.)
    # Largest shortening factor below all local caps with a bounded rate of change.
    x=rate*(T[1:]+T[:-1])*.5
    left=np.minimum.accumulate(cap-x)+x
    right=np.minimum.accumulate((cap+x)[::-1])[::-1]-x
    f=np.minimum(cap,np.minimum(left,right))
    if np.any(f[locked]<-1.e-9):raise ValueError('Braking ramp overlaps protected process')
    f[locked|tiny]=0.
    cost=f*dt
    cost[abs(cost)<1.e-11]=0.
    new=T-np.r_[0.,np.cumsum(cost)]
    # Preserve source order where two binary64 values round to the same instant.
    for i in np.flatnonzero(np.diff(new)<=0):
        while i+1<len(new)and new[i+1]<=new[i]:
            new[i+1]=np.nextafter(new[i],np.inf);i+=1
    if np.any(np.diff(new)<=0) or np.any(minimum>np.diff(new)+1.01e-10):
        raise ValueError('Time reserve is insufficient')
    return new,f

def retime(t,axes,tool,gun,arms,axis_limits,air_limits,process_limits,
           switch_times,*,rate=2.,gain=1.5,switch_guard=.05):
    """Map a common command clock without changing arm positions or process durations.
    Limits by robot; distances in metres, angles in radians, time in seconds.
    Use the active tool on the left endpoint of each source segment.
    """
    keys=set(axes)
    if not keys or any(set(x)!=keys for x in (tool,gun,arms,axis_limits,air_limits,process_limits)):
        raise ValueError('Missing robot-specific data')
    if not np.isfinite(switch_guard) or switch_guard<0:
        raise ValueError('Nonnegative switch guard required')
    dt=np.diff(t)
    if not len(dt) or not np.isfinite(t).all() or not (dt>0).all():
        raise ValueError('Increasing common times required')
    lb=np.zeros_like(dt)
    protected=np.zeros(len(dt),dtype=bool)
    guard=protected.copy()
    records={}
    for r in sorted(keys):
        q=axes[r];symbols=tool[r];limits=np.asarray(axis_limits[r])
        if len(q)!=len(t) or len(symbols)!=len(t)or len(gun[r])!=len(t) or limits.shape!=(q.shape[1],):
            raise ValueError('Inconsistent trace or axis count')
        if q.ndim!=2 or not np.isfinite(q).all():
            raise ValueError('Finite axes required')
        if set(np.unique(symbols))-set(arms[r]):raise ValueError('Unknown tool')
        if not np.all(np.isfinite(limits)&(limits>0)) or not 0<air_limits[r]<np.inf or not 0<process_limits[r]<np.inf:
            raise ValueError('Invalid speed cap')
        air=~np.asarray(gun[r],bool)[:-1]
        protected|=~air
        guard|=symbols[:-1]!=symbols[1:]
        speed=np.where(air,air_limits[r],process_limits[r])
        u,d=needs(arms[r],q,symbols,limits,1.)
        d/=speed
        flagged=d>dt+1.e-10
        pending=flagged.copy()
        lower=np.zeros_like(dt)
        for parts in (8,64,512):
            if not pending.any():break
            for ix,arm in arms[r].items():
                k=np.flatnonzero(pending&(symbols[:-1]==ix))
                if not len(k):continue
                low,high=tighten(arm,q[k],q[k+1],dt[k],ratio=speed[k],parts=parts)
                d[k]=np.minimum(d[k],high)
                lower[k]=np.maximum(lower[k],low)
            pending&=(d>dt+1.e-10)&(lower<=dt+1.e-10)
        records[r]=dict(initial_axis_excess=int(np.sum(u>dt+1.e-10)),initial_tool_excess=int(np.sum(lower>dt+1.e-10)),
                        initial_unresolved=int(pending.sum()),peak_witness_ratio=float(np.max(lower/dt)),
                        witness_times=t[:-1][lower>dt+1.e-10].tolist())
        lb=np.maximum(lb,np.maximum(u,d))
    for x in switch_times:
        guard[max(0,np.searchsorted(t,x-switch_guard)-1):np.searchsorted(t,x+switch_guard)+1]=True
    moved,f=smooth(t,lb,protected,no_acceleration=guard,rate=rate,gain=gain)
    after=np.diff(moved)
    if np.any(np.abs(after[protected]-dt[protected])>1.e-10)or np.any(after[guard]+1.e-10<dt[guard]):
        raise ValueError('Protected timing changed')
    return moved,dict(arms=records,rate=rate,gain=gain,switch_guard=switch_guard,
        duration_tolerance_s=1.01e-10,old_s=float(t[-1]),new_s=float(moved[-1]),
        saved_s=float(t[-1]-moved[-1]),braking_s=float(np.maximum(after-dt,0).sum()),
        accelerated_s=float(np.maximum(dt-after,0).sum()),max_period_s=float(np.max(after)),
        shortened=int(np.sum(after<dt-1.e-10)),lengthened=int(np.sum(after>dt+1.e-10)),
        peak_ratio_above_100ns=float(np.max((lb/after)[after>=1.e-7])),
        short_intervals=int(np.sum(after<1.e-7)),max_required_excess_s=float(np.max(lb-after)),
        max_process_change_s=float(np.max(np.abs(after[protected]-dt[protected]),initial=0.)))


def propose_time_map(clock,load_arm,limits,*,rate=2.,gain=1.5,switch_guard=.05):
    """Return a proposal for encode_joint_air_time_map, never a certified result.

    clock is the full shared execution with the original event nodes. For
    each robot limits supplies a vector of axis speed limits (rail first)
    and the two TCP caps. Only left-endpoint gun and tool states apply.
    """
    rows=clock['rows']
    names=sorted(rows[0]['robots'])
    t=np.array([x['time_s'] for x in rows],dtype=float)
    if t[0]!=0 or t[-1]!=clock['Cmax_s'] or set(limits)!=set(names):
        raise ValueError('Clock extent or robot limits do not match')
    if any(x['robots'].keys()!=rows[0]['robots'].keys() for x in rows):
        raise ValueError('Missing state on the shared clock')
    source=clock['original_events']
    event_times=np.unique([e['time_s'] for e in source])
    if not np.all(np.isin(event_times,t)):
        raise ValueError('Every original event must be represented')
    qs={};ids={};guns={};arms={}
    for r in names:
        seq=[x['robots'][r] for x in rows]
        qs[r]=np.array([x['q7'] for x in seq],dtype=float)
        guns[r]=np.array([x['glue_on'] for x in seq],dtype=bool)
        lookup={}
        ids[r]=np.array([lookup.setdefault(x['tool_symbol'],len(lookup)) for x in seq])
        arms[r]={idx:load_arm(r,sym)for sym,idx in lookup.items()}
    def values(k):
        return {r:limits[r][k]for r in names}
    switches=[e['time_s']for e in source if e['event_code']=='NOZZLE_SELECT']
    mapped,report=retime(t,qs,ids,guns,arms,values('axis_speeds'),values('air_m_s'),
                        values('dispense_m_s'),switches,rate=rate,gain=gain,switch_guard=switch_guard)
    before=np.diff(t);after=np.diff(mapped)
    # Do not multiply interpolated nodes for rounding-only slope changes.
    fractions=np.where(np.abs(before-after)<1.e-11,1.,after/before)
    return dict(schema='joint_gun_off_time_map/v1',
        source_clock_sha256=clock['clock_sha256'],
        source_command_clock_sha256=clock['command_clock_sha256'],
        robot_ids=names,source_times_s=t.tolist(),mapped_times_s=mapped.tolist(),
        fractions=fractions.tolist(),original_Cmax_s=float(t[-1]),
        proposed_Cmax_s=float(mapped[-1]),shortened_interval_count=report['shortened'],
        speed_audit=report,accepted=False,joint_verified=False)

