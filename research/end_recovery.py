"""Recover routes beyond the outer windows using tool-centred wrist seeds."""
from functools import lru_cache
from collections import Counter
from window_batch import through, recover_trip, follow_seed, branch_options
from bridge_local import repair_bridge
from scipy.stats import qmc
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
    for x,passed in feedback:a.learning.observe('recovery',x,passed)
    a.learning.fit('recovery')
