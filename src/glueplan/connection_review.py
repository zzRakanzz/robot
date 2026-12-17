"""Recheck gun-off proposals from a single current station, before peer timing."""
from math import ceil, isfinite
from functools import lru_cache
import numpy as np


def review_connections(transfers, arms, certified, clearance, *, margin=.001,
                       on_result=None, station_identity=None, constraints=None, on_samples=None):
    """Return sampled evidence only. Never modify the input proposal clocks.

    certified(robot, tool, a, b, seconds) checks all axis and TCP speeds.
    clearance(robot, tool, q) returns minimum clearance in metres, negative
    if any registered static check fails. Selections apply from their knot.
    """
    if not isfinite(margin) or margin<0:
        raise ValueError('Invalid threshold')
    scope=None
    if station_identity is not None or constraints is not None:
        from .fleet_evidence import connection_scope
        if not constraints or constraints['margin_m']!=margin:
            raise ValueError('Different review threshold')
        scope=connection_scope(station_identity,transfers,constraints)
    @lru_cache(maxsize=32768)
    def gap(r,tool,q):
        v=float(clearance(r,tool,np.asarray(q,float)))
        if not isfinite(v):
            raise ValueError('Missing static evidence')
        return v

    rows=[]
    for p in transfers:
        r=p['robot_id']
        q=np.asarray(p['q7'],float)
        t=np.asarray(p['time_s'],float)
        tools=p['tool_symbols']
        if (q.ndim!=2 or q.shape[1]<2 or t.shape!=(len(q),) or len(q)<2
                or not np.isfinite(q).all() or not np.isfinite(t).all()
                or t[0]!=0 or not np.all(np.diff(t)>0) or len(tools)!=len(q)
                or len(p['glue_on'])!=len(q) or any(p['glue_on'])):
            raise ValueError('Invalid air motion')
        row=dict(robot=r,proposal=p['proposal_id'],samples=0,minimum_m=None,
                 failure=None,joint_verified=False)
        spans=np.diff(t)
        counts=[max(2,ceil(dt/.025),ceil(d[0]/.004),ceil(d[1:].max()/.01))
                for d,dt in zip(abs(np.diff(q,axis=0)),spans)]
        total=sum(counts)+len(counts)
        def notify():
            on_samples(dict(stage='fleet_connection_samples',robot_id=r,message=p['proposal_id'],
                       source_task_id=p.get('source_task_id'),target_task_id=p.get('target_task_id'),
                       completed=row['samples'],total=total))
        if on_samples and total>128:
            notify()
        for i,dt in enumerate(spans):
            tool=tools[i]
            a,b=q[i:i+2]
            lo,hi=np.asarray(arms[r,tool].axis_bounds).T
            if not ((q[i:i+2]>=lo)&(q[i:i+2]<=hi)).all():
                row['failure']=dict(kind='axis',edge=i,tool=tool)
                break
            if not certified(r,tool,a,b,float(dt)):
                row['failure']=dict(kind='timing',edge=i,tool=tool)
                break
            n=counts[i]
            for k in range(n+1):
                x=a if k==0 else b if k==n else a+(b-a)*(k/n)
                value=gap(r,tool,tuple(x))
                row['samples']+=1
                if row['minimum_m'] is None or value<row['minimum_m']:
                    row['minimum_m']=value
                if value<margin:
                    row['failure']=dict(kind='clearance',edge=i,tool=tool,
                                        fraction=k/n,time_s=t[i]+dt*(k/n))
                    break
                if on_samples and total>128 and (row['samples']%128==0 or row['samples']==total):
                    notify()
            if row['failure']:
                break
        row['static_pass']=row['failure'] is None
        rows.append(row)
        if on_result:
            on_result(row.copy())
    return dict(records=rows,scope=scope,unique_samples=gap.cache_info().misses,
                passed=sum(row['static_pass'] for row in rows),joint_verified=False)


def repair_connection_gaps(transfers,records,arms,certified,clearance,*,limit,margin=.001):
    """Share a clearance-guided bend for the same undirected edge in one solve.

    Only internal failures during gun-off motion are eligible. Keep the original
    knots, command times and selected tool. Test each incident trajectory again.
    """
    reviewed={v['proposal']:v for v in records}
    hints={}
    updated=[]
    changes=[]
    for path in transfers:
        r=path['robot_id']
        key=path['proposal_id']
        row=reviewed[key]
        original=path
        bends=[]
        for _ in range(limit):
            failure=row.get('failure') or {}
            if failure.get('kind')!='clearance' or not 0.<failure['fraction']<1.:
                break
            i=failure['edge']
            u=failure['fraction']
            tool=path['tool_symbols'][i]
            t=path['time_s']
            ts=t[i]+u*(t[i+1]-t[i])
            x,y=np.array(path['q7'][i:i+2],float)
            witness=x+u*(y-x)
            token=(r,*sorted((tuple(x),tuple(y))))
            lo,hi=np.asarray(arms[r,tool].axis_bounds,float).T
            def proposals():
                if token in hints:
                    yield hints[token],True
                # Estimate a direction in axis space from two-sided gap probes.
                # Lengths use metres for travel and radians for the rotary axes.
                for step in (.0001,.0005,.002):
                    probes=[]
                    for offset in np.eye(len(x))*step:
                        for side in (1.,-1.):
                            candidate=witness+side*offset
                            if np.all(candidate>=lo) and np.all(candidate<=hi):
                                gap=clearance(r,tool,candidate)
                                if gap>=margin:
                                    probes.append((gap,candidate))
                    if probes:
                        direction=sum((point-witness)*(gap-margin+1.e-6)
                                      for gap,point in probes)
                        norm=np.linalg.norm(direction)
                        if norm>1.e-12:
                            yield witness+step*direction/norm,False
                        for _,point in sorted(probes,key=lambda p:-p[0]):
                            yield point,False
            for z,reused in proposals():
                if not (np.all(z>=lo) and np.all(z<=hi)):
                    continue
                local=dict(robot_id=r,proposal_id=key,time_s=[0.,ts-t[i],t[i+1]-t[i]],
                           q7=[x,z,y],tool_symbols=[tool]*3,glue_on=[False]*3)
                proof=review_connections([local],arms,certified,clearance,margin=margin)
                if proof['passed']:
                    break
            else:
                break
            hints[token]=z
            bends.append(dict(time_s=ts,original=witness.tolist(),replacement=z.tolist(),
                              edge=i,reused_hint=reused,tool=tool))
            path=dict(path,current_connection_verified=False,static_geometry_path_reused=False)
            for field,value in [('time_s',ts),('q7',z.tolist()),('tool_symbols',tool),('glue_on',False)]:
                path[field]=path[field][:i+1]+[value]+path[field][i+1:]
            row=review_connections([path],arms,certified,clearance,margin=margin)['records'][0]
            if row['static_pass']:
                reviewed[key]=row
                changes.append(dict(proposal=key,robot=r,adjustments=bends))
                break
        updated.append(path if reviewed[key]['static_pass'] else original)
    return updated,[reviewed[v['proposal']] for v in records],changes
