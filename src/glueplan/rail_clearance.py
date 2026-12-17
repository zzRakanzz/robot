"""Keep a moving nozzle on the source path while separating carriage bases."""
import numpy as np


def shift_stroke(path,event_index,arm,rail,*,tolerance=.00002):
    """Propose a fixed-rail alternative for a stroke between two dry moves.

    Preserve the original tip target at each knot. This is a proposal only.
    Recheck interpolation, body clearance, both dry joins, speed and peers.
    """
    events=path['events']
    if not 0<event_index<len(events)-1 or events[event_index]['phase']!='glue':
        raise ValueError('Expected an interior dispense event')
    if any(events[i]['phase'] not in ('air','enter','exit') for i in (event_index-1,event_index+1)):
        return None
    bounds=np.asarray(arm.axis_bounds,float)
    if not bounds[0,0]<=rail<=bounds[0,1]:return None
    a,b=[path['time_s'].index(events[event_index][key]) for key in ('start','end')]
    states=list(path['q7'])
    for i in range(a,b+1):
        x=np.asarray(states[i],float)
        y=x.copy()
        y[0]=rail
        target,axis,_=arm.process_point(x)
        for _ in range(24):
            point,direction,jacobian,angular=arm.point_and_jacobian(y)
            delta=target-point
            if np.linalg.norm(delta)<tolerance and (
                    axis is None or np.linalg.norm(axis-direction)<1.e-4):break
            # Preserve the spray direction while leaving nozzle roll free.
            if axis is not None:
                jacobian=np.vstack((jacobian,.3*angular))
                delta=np.r_[delta,.3*(axis-direction)]
            free=jacobian[:,1:]
            update=free.T@np.linalg.solve(free@free.T+.0001*np.eye(len(delta)),delta)
            y[1:]+=update/max(1.,np.max(np.abs(update))/.25)
        else:return None
        if not ((bounds[:,0]<=y)&(y<=bounds[:,1])).all():return None
        states[i]=y.tolist()
    return dict(path,q7=states)


def stretch_joins(path,index,required_time):
    """Allow extra time only for the two dry edges adjoining a moved bead."""
    e=path['events'][index]
    times=path['time_s']
    a,b=[times.index(e[key]) for key in ('start','end')]
    increments={}
    for k,neighbor in ((a-1,index-1),(b,index+1)):
        edge=path['events'][neighbor]
        if edge['phase'] not in ('air','enter','exit'):
            raise ValueError('Rail change requires two dry links')
        dt=required_time(edge['tool'],*path['q7'][k:k+2])
        if dt is None:return None
        if not np.isfinite(dt) or dt<=0:raise ValueError('Invalid dry duration')
        increments[k+1]=max(0.,dt-(times[k+1]-times[k]))
    clock={}
    extra=0.
    for i,t in enumerate(times):
        extra+=increments.get(i,0.)
        clock[t]=t+extra
    return dict(path,time_s=[clock[t] for t in times],
                events=[dict(v,start=clock[v['start']],end=clock[v['end']]) for v in path['events']])


def separate_bases(path,event_index,arm,peer_states,clearance,*,step=.02,margin=.007):
    """Yield offsets in increasing order of travel, using peer samples as a filter."""
    if not np.isfinite(step) or step<=0:raise ValueError('Expected positive rail step')
    e=path['events'][event_index]
    a,b=[path['time_s'].index(e[k]) for k in ('start','end')]
    midpoint=(a+b)//2
    origin=path['q7'][midpoint][0]
    lo,hi=arm.axis_bounds[0]
    for n in range(1,int(np.ceil((hi-lo)/step))+1):
        for sign in (-1.,1.):
            rail=np.clip(origin+n*sign*step,lo,hi)
            if abs(rail-origin)<(n-1)*step+1e-10:continue
            trial=shift_stroke(path,event_index,arm,float(rail))
            if trial is None:continue
            if all(clearance(trial['q7'][i],peer)>=margin
                   for i in (midpoint,a,b) for peer in peer_states):
                yield trial
