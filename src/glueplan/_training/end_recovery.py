"""Recover routes beyond the outer windows using tool-centred wrist seeds."""
from functools import lru_cache
from collections import Counter
from window_batch import through, recover_trip, follow_seed, branch_options
from bridge_local import repair_bridge
from scipy.stats import qmc
from scipy.spatial.transform import Rotation
from aperture import Portal
import numpy as np
from glueplan.rail_seeds import follow_target

def approach(arm,xyz,outer,surface,*,power=10):
    """Choose a wrist on the reach sphere and solve the elbow on both rail branches."""
    portals=[Portal(arm,(0,0,1),surface,None,direction=d) for d in (outer,-outer)]
    p=portals[0]
    length=np.linalg.norm(arm.mount[:3,:3]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)+arm.mount[:3,3]-arm.pivots[4])
    for h in qmc.Sobol(6,seed=421).random_base2(power):
        j=min(int(h[0]*len(xyz)),len(xyz)-1)
        goal=np.asarray(xyz[j])
        z=-.15+1.13*h[1]
        phi=(h[2]*1.30-.24)*np.pi/2
        ray=np.array([outer*np.cos(phi)*np.sqrt(1-z*z),p.sign*np.sin(phi)*np.sqrt(1-z*z),z])
        w=goal+ray*length
        b=max(p.lo[2],-.54)+h[3]*(min(p.hi[2],1.23)-max(p.lo[2],-.54))
        for portal in portals:
            q=portal.inverse(w[0],p.sign*(w[1]-surface),w[2],b,-ray,np.pi*(2*h[4]-1))
            if q is None:continue
            if abs(q[4])>np.pi/2 or h[5]<.18:
                alt=q.copy()
                alt[4]-=np.pi if q[4]>=0 else -np.pi
                alt[5]*=-1
                if np.all((alt>=p.lo)&(alt<=p.hi)):q=alt
            x=follow_target(arm,q,goal,iterations=10)
            if x is not None:yield j,x


def end_direction(curve, windows):
    x=np.mean(curve,axis=0)[0]
    if x<windows[0][0]:return -1
    if x>windows[-1][0]:return 1
    return 0


def candidates(a,k,r,direction,plane):
    curve=a.curves[k]
    results=[]
    for (owner,t),arm in a.arms.items():
        if owner!=r:continue
        valid=complete=0
        for j,q in approach(arm,curve,direction,plane):
            if a.clear(r,t,q)<.001:continue
            valid+=1
            trace=follow_seed(arm,curve,dict(goal=j,q=q),
                lambda y:a.clear(r,t,y),clearance_cap=.0012)
            if trace['failed'] is None:
                results.append(dict(task=k,robot=r,tool=t,
                    process=dict(q7=trace['q7'],source_u=trace['u'])))
                complete+=1
            if complete>=3 or valid>=12:break
    return results


def frames(v):
    x=v/np.linalg.norm(v,axis=-1,keepdims=True)
    y=np.cross([0.,0.,1.],x)
    y=y/np.linalg.norm(y,axis=-1,keepdims=True)
    return np.stack((x,y,np.cross(x,y)),axis=-1)

def probes(m,goals,side,direction,power):
    h=qmc.Sobol(5,seed=730).random_base2(power)
    idx=np.floor(h[:,0]*len(goals)).astype(int)
    z=1.8*h[:,1]-.81
    phi=2*np.pi*h[:,2]
    radius=np.sqrt(1-z*z)
    ray=np.stack((radius*np.cos(phi)*direction,radius*np.sin(phi)*side,z),axis=-1)
    tip=m.physical_tip+m.virtual_extension_m*m.spray_axis
    v=m.mount[:3,:3]@tip+m.mount[:3,3]-m.pivots[4]
    roll=Rotation.from_rotvec(np.outer(h[:,3]*2*np.pi,[1.,0.,0.])).as_matrix()
    R=frames(-ray)@roll@frames(v).T
    wrist=np.asarray(goals)[idx]-R@v
    H=np.zeros((len(idx),4,4))
    H[:,:3,:3]=R@m.mount[:3,:3]
    H[:,:3,3]=np.asarray(goals)[idx]-H[:,:3,:3]@tip
    H[:,3,3]=1.
    return zip(idx,wrist,R,H,h[:,4])

def solve_wrist(m,portals,w,R,phase):
    p=portals[0]
    lo,hi=max(p.lo[2],-.59),min(p.hi[2],1.26)
    for b in lo+np.mod(phase+np.arange(12)*.61803398875,1.)*(hi-lo):
        for pt in portals:
            result=pt.shoulder(w[0],pt.sign*(w[1]-pt.surface),w[2],b)
            if result is None:continue
            q,_=result
            angles=Rotation.from_matrix(m.transforms(q)[3][:3,:3].T@R).as_euler('XYX')
            for shift in (False,True):
                a=angles.copy()
                if shift:
                    a[[0,2]]+=np.pi
                    a[1]*=-1.
                q[4:]=(a+np.pi)%(2*np.pi)-np.pi
                if np.all(q>=p.lo) and np.all(q<=p.hi):yield q.copy()


def tool_candidates(a,k,r,direction,plane):
    """Solve the nozzle pose first in crowded areas, then check the complete arm."""
    curve=a.curves[k]
    rows=[]
    for (owner,t),arm in a.arms.items():
        if owner!=r:continue
        portals=[Portal(arm,(0,0,1),plane,None,direction=i) for i in (direction,-direction)]
        valid=complete=0
        for j,w,R,H,h in probes(arm,curve,portals[0].sign,direction,12):
            if not a.static.tool_free(H):continue
            for q in solve_wrist(arm,portals,w,R,h):
                if a.clear(r,t,q)<.001:continue
                valid+=1
                tr=follow_seed(arm,curve,dict(goal=j,q=q),lambda v:a.clear(r,t,v),clearance_cap=.0012)
                if tr['failed'] is None:
                    rows.append(dict(task=k,robot=r,tool=t,process=dict(q7=tr['q7'],source_u=tr['u'])))
                    complete+=1
                    break
                if valid>=10:break
            if complete>=4 or valid>=10:break
    return rows


def prefixes(trips):
    for trip in trips.values():
        line=trip['q7']
        for j in range(1,len(line),4):
            yield dict(bridge=dict(via=line[1:j+1]))


def attempt(a,k,r,strokes,deep,roots,feedback):
    from cold_station import hold
    park=hold(a.regs[r])
    target=a.curves[k]
    @lru_cache(64000)
    def check(t,q):return a.clear(r,t,np.array(q))
    counts=Counter()
    options=[]
    for row in strokes:
        t=row['tool']
        arm=a.arms[r,t]
        options.extend(branch_options(roots,row,arm,a.speeds,limit=16))
    # All outlets share the same carriage limits and joint ranges.
    if not options:return None,counts
    options=a.learning.joins(options,target,a.physical[r],a.speeds)
    seen=set()
    for (x,y,row),feat in options:
        t=row['tool']
        arm=a.arms[r,t]
        def gap(q):return check(t,tuple(q))
        def duration(x,y,on):return a.edge(r,t,tuple(x),tuple(y),on)
        if deep:
            if tuple(x)in seen:continue
            seen.add(tuple(x))
            if len(seen)>3:break
            group=[v for v in strokes if v['tool']==t]
            row=through([park['q7'][0]]+row['bridge']['via'],group,arm,lambda q:gap(q)>=.001,seed=421+len(seen),budget=3500)
            if not row:continue
        elif not all(gap(x+f*(y-x))>=.001 for f in (.5,.8,.2,.95,.05,.35,.65)):
            feedback.append((feat,False))
            counts['blocked']+=1
            continue
        for j in range(2):
            ans=recover_trip(k,target,park,arm,dict(robot=r,tool=t,bridges=[row['bridge']]),gap,duration,anchors=0,process_hint=row['process'],clearance_cap=.0012)
            counts[ans['stage']]+=1
            if not deep and not j and ans['stage']!='refine':
                feedback.append((feat,ans['stage']=='static_pass'))
            if ans['stage']=='static_pass':
                return dict(robot=r,proposal=row,trip=ans['trip']),counts
            if j or ans['stage']!='connection':break
            row=repair_bridge(park['q7'][0],row,arm,gap,lambda u,v:duration(u,v,False))
            if not row:break
        if not deep and sum(counts.values())-counts['blocked']>=7:break
    return None,counts


def side_options(arm,src,valid,variant):
    """Move toward the base before lifting when the nozzle is boxed in."""
    lo,hi=arm.axis_bounds.T
    count=0
    for z in qmc.Sobol(6,seed=192).random_base2(8):
        j=int(z[0]*len(src['q7']))
        q=np.array(src['q7'][j])
        target=arm.process_point(q)[0]
        side=np.sign(arm.base_zero[1,3]-target[1])
        toward=np.array([(z[1]-.7)*.2,side*(.04+z[2]*.11),(z[3]-.52)*.12])
        seed=q.copy()
        seed[0]+=(z[4]-.5)*.18
        seed[2]+=(z[5]-.5)*.22
        v=follow_target(arm,np.clip(seed,lo,hi),target+toward)
        if v is None or not valid(v):continue
        if not all(valid(q+s*(v-q)) for s in (.12,.35,.68,.9)):continue
        count+=1
        power,elbow,wrist,limit=variant
        for b in qmc.Sobol(7,seed=412+count).random_base2(power):
            delta=(b-.5)*[.45,.38,.55,.55,.7,.8,.8]
            delta[3]+=elbow
            delta[5]+=wrist
            h=np.clip(v+delta,lo,hi)
            if not valid(h) or not all(valid(v+s*(h-v))for s in (.1,.35,.68,.9)):continue
            yield v,q,dict(bridge=dict(u=src['source_u'][j]),high=h)
        if count>=limit:break


def lift_connection(a,k,r,strokes,feedback):
    """Lift from a feasible stroke toward free space, then verify both directions."""
    from aperture import shorten
    from cold_station import hold
    park=hold(a.regs[r])
    home=np.asarray(park['q7'][0])
    counts=Counter()
    samples=qmc.Sobol(8,seed=581).random_base2(8)
    for variant in (None,(6,-.34,-.26,10),(8,-.19,.08,18)):
        for row in strokes:
            t=row['tool']
            arm=a.arms[r,t]
            src=row['process']
            lo,hi=arm.axis_bounds.T
            @lru_cache(64000)
            def distance(v):return a.clear(r,t,np.array(v))
            def gap(q):return distance(tuple(q))
            def valid(q):return gap(q)>=.001
            def duration(x,y,on):return a.edge(r,t,tuple(x),tuple(y),on)
            options=[]
            if variant:
                options=list(side_options(arm,src,valid,variant))
            else:
                for z in samples:
                    j=int(z[0]*len(src['q7']))
                    q=np.asarray(src['q7'][j])
                    delta=(z[1:]-.5)*[.5,.38,.55,.55,.7,.8,.8]
                    delta[3]-=.38
                    delta[5]-=.36
                    v=np.clip(q+delta,lo,hi)
                    if not valid(v):continue
                    if not all(valid(q+s*(v-q)) for s in (.12,.35,.68,.9)):continue
                    options.append((v,q,dict(bridge=dict(u=src['source_u'][j]))))
                    if len(options)>=12:break
            counts['lift_candidates']+=len(options)
            for (v,q,item),features in a.learning.joins(options,a.curves[k],arm,a.speeds):
                if variant:
                    high=item['high']
                    ways=([home,high,v,q],[home,np.r_[high[0],home[1:]],high,v,q])
                else:
                    high=v.copy()
                    high[3]=max(lo[3],v[3]-.42)
                    ways=([home,v,q],[home,high,v,q],[home,np.r_[v[0],home[1:]],high,v,q])
                for way in ways:
                    if not all(valid(p) for p in way[1:-2]):continue
                    path=shorten(way,valid)
                    if not path:continue
                    bridge=dict(index=0,u=item['bridge']['u'],via=[p.tolist()for p in path[1:-1]])
                    ans=recover_trip(k,a.curves[k],park,arm,dict(robot=r,tool=t,bridges=[bridge]),gap,duration,
                                     anchors=0,process_hint=src,clearance_cap=.0012)
                    counts[ans['stage']]+=1
                    if ans['stage']=='static_pass':
                        counts['side_shift' if variant else 'direct_lift']+=1
                        feedback.append((features,True))
                        return dict(robot=r,proposal=dict(row,bridge=bridge),trip=ans['trip']),counts
                    # A failed segment from home does not invalidate the local lift.
                    break
    return None,counts


def recover_ends(a,openings,choices,found,notify):
    # Keep the candidate pool fixed while comparing alternatives.
    pending=set(a.curves)-{k for routes in found.values() for k in routes}
    roots={}
    deferred=[]
    feedback=[]
    for k in sorted(pending):
        for r,*_ in choices[k]:
            if not found[r] or r not in a.allowed[k]:continue
            windows,plane,lo,hi=openings[r]
            outer=end_direction(a.curves[k],windows)
            if not outer:continue
            x=np.mean(a.curves[k],axis=0)[0]
            # Try the nearer carriages first. Distant ones remain eligible.
            if x<lo-.5 or x>hi+.5:
                deferred.append((k,r,outer,plane,None))
                continue
            if r not in roots:roots[r]=list(prefixes(found[r]))
            strokes=candidates(a,k,r,outer,plane)
            hit,counts=attempt(a,k,r,strokes,False,roots[r],feedback)
            if hit:found[r][k]=hit['trip']
            elif strokes:deferred.append((k,r,outer,plane,strokes))
            notify(k,r,dict(counts,method='wrist',strokes=len(strokes)))
            if hit:break
    solved={k for routes in found.values() for k in routes}
    for k,r,outer,plane,strokes in deferred:
        if k in solved:continue
        if r not in roots:roots[r]=list(prefixes(found[r]))
        if strokes is None:
            strokes=candidates(a,k,r,outer,plane)
            hit,counts=attempt(a,k,r,strokes,False,roots[r],feedback)
            if hit:
                found[r][k]=hit['trip']
                solved.add(k)
            notify(k,r,dict(counts,method='wrist',strokes=len(strokes)))
            if hit:continue
        if not strokes:continue
        hit,counts=attempt(a,k,r,strokes,True,roots[r],feedback)
        if hit:
            found[r][k]=hit['trip']
            solved.add(k)
        notify(k,r,dict(counts,method='indirect',strokes=len(strokes)))
    # New complete excursions can open access for a neighbouring route.
    roots.clear()
    indirect=[]
    for k in sorted(pending-solved):
        for r,_,direction,_ in choices[k]:
            if not found[r] or r not in a.allowed[k]:continue
            plane=openings[r][1]
            strokes=tool_candidates(a,k,r,direction,plane)
            if r not in roots:roots[r]=list(prefixes(found[r]))
            hit,counts=attempt(a,k,r,strokes,False,roots[r],feedback)
            if hit:
                found[r][k]=hit['trip']
                solved.add(k)
            elif strokes:indirect.append((k,r,strokes))
            notify(k,r,dict(counts,method='tool',strokes=len(strokes)))
            if hit:break
    for k,r,strokes in indirect:
        if k in solved:continue
        hit,counts=lift_connection(a,k,r,strokes,feedback)
        if hit:
            found[r][k]=hit['trip']
            solved.add(k)
        notify(k,r,dict(counts,method='lift',strokes=len(strokes)))
        if hit:continue
        hit,counts=attempt(a,k,r,strokes,True,roots[r],feedback)
        if hit:
            found[r][k]=hit['trip']
            solved.add(k)
        notify(k,r,dict(counts,method='tool_bridge',strokes=len(strokes)))
    for x,passed in feedback:a.learning.observe('recovery',x,passed)
    a.learning.fit('recovery')
