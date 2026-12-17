"""Propose passages through a registered vehicle. No route or previous solution is read.

Coordinates are XYZ metres in the vehicle frame. The analytic shoulder model
assumes the SDK ABB installation with rail parallel to X and local X reversed.
"""
from math import sin,cos,asin,atan2,pi,hypot
import numpy as np
from scipy.stats import qmc
from scipy.ndimage import distance_transform_edt, maximum_filter, binary_closing
from glueplan.frontiers import extend_air_frontiers
from glueplan.pose_ranking import OnlineAirRanker
from glueplan.rail_seeds import follow_target
from glueplan.route_recovery import follow_seed
from glueplan.opening_modes import dry_indices


def windows(samples,side,cell=.008):
    lo=np.min([v.min(axis=0)for v in samples],0)
    hi=np.max([v.max(axis=0)for v in samples],0)
    cy=.5*(lo[1]+hi[1]);half=.5*(hi[1]-lo[1]);h=hi[2]-lo[2]
    grid=np.zeros(tuple(np.ceil((hi-lo)[::2]/cell).astype(int)+2),bool)
    for points in samples:
        y=(points[:,1]-cy)*side
        ids=(y>.62*half)&(points[:,2]>lo[2]+h*.3)
        nodes=((points[ids,::2]-lo[::2])/cell).astype(int)
        grid[tuple(nodes.T)]=True
    grid=binary_closing(grid,iterations=2)
    grid[:,0]=True;grid[:,-1]=True
    dist=distance_transform_edt(~grid)*cell
    dist[:,:int(.5*h/cell)]=0
    peaks=np.nonzero((dist==maximum_filter(dist,size=25))&(dist>.095))
    out=[]
    for i,j in zip(*peaks):
        if dist[i,j]<.09 or j<.50*h/cell or dist[i,j]>.35*h:continue
        x,z=lo[::2]+cell*(np.array([i,j])+.5)
        out.append([float(x),float(z),round(float(dist[i,j]),4)])
    keep=[]
    for p in sorted(out,key=lambda p:-p[2]):
        if all(abs(q[0]-p[0])>.22 for q in keep):keep.append(p)
    return np.array(keep),lo,hi

def side_openings(arm, samples):
    """Return (X, Z, radius) proposals and a side plane, never a clearance test."""
    center=(max(v[:,1].max()for v in samples)+min(v[:,1].min()for v in samples))/2
    side=np.sign(arm.base_zero[1,3]-center)
    wins,lo,hi=windows(samples,side)
    plane=center+side*(hi[1]-lo[1])*.4
    return [v for v in wins if lo[0]+v[2]<v[0]<hi[0]-v[2] and v[2]<.16*(hi[2]-lo[2])],plane


class _Spent(Exception):
    pass


class Portal:
    def __init__(self,m,opening,surface,check,*,direction=1,front=False):
        if direction not in (-1,1):
            raise ValueError('Window direction must be a sign')
        self.direction=direction
        self.front=front
        self.m=m
        self.x,self.z,self.r=opening
        self.xb,self.yb,self.zb=m.base_zero[:3,3]
        self.lo,self.hi=m.axis_bounds.T
        self.sign=1 if surface<self.yb else -1
        self.surface=surface
        self.distance=abs(self.yb-surface)
        p=m.pivots
        self.offset=p[1,0]
        self.length=p[2,2]-p[1,2]
        self.height=p[1,2]+self.zb
        self.rise=p[3,2]-p[2,2]
        self.forearm=p[4,0]-p[1,0]
        self.link=hypot(self.rise,self.forearm)
        self.tilt=atan2(self.rise,self.forearm)
        self.tool_length=np.linalg.norm(m.mount[:3,:3]@m.physical_tip+m.mount[:3,3]-p[4])
        self.calls=0;self.check=check
    def aim(self,theta):
        return self.sign*(pi-theta if self.direction>0 else theta)
    def allowed(self,q):
        if q is None or not ((q>=self.lo)&(q<=self.hi)).all():return False
        self.calls+=1
        return self.check(q)
    def shoulder(self,x,y,z,b):
        # y is distance outwards from the selected side plane.
        m=self.m
        u=self.offset+self.length*sin(b)
        h=self.height+self.length*cos(b)
        if abs(h-z)>self.link:return
        beta=asin((h-z)/self.link)+self.tilt
        rho=u+self.link*cos(beta-self.tilt)
        if rho<=abs(self.distance-y):return
        a=self.aim(asin((self.distance-y)/rho))
        rail=(x+rho*cos(a)-self.xb)/m.rail_sign
        if not self.lo[0]<=rail<=self.hi[0] or not self.lo[1]<=a<=self.hi[1]:return
        q=np.array([rail,a,b,beta-b,0.,0.,0.])
        if np.all(q[:4]>=self.lo[:4]) and np.all(q[:4]<=self.hi[:4]):return q,beta

    def inverse(self,x,y,z,b,direction,roll):
        result=self.shoulder(x,y,z,b)
        if result is None:return
        q,beta=result
        a=q[1]
        q[6]=roll
        # Express the proposed barrel direction in the elbow frame.
        dx,dy,dz=direction
        f=-dx*cos(a)-dy*sin(a)
        v=dx*sin(a)-dy*cos(a)
        U=f*cos(beta)-dz*sin(beta)
        W=f*sin(beta)+dz*cos(beta)
        q[4]=atan2(-v,W); q[5]=-atan2(hypot(v,W),U)
        return q if ((self.lo<=q)&(q<=self.hi)).all() else None
    def edge(self,a,b,step=.018):
        delta=abs(b-a)
        n=max(2,int(np.ceil(max(2.5*delta[0],max(delta[1:]))/step)))
        return all(self.allowed(a+(b-a)*f)for f in (np.arange(1,n)/n))
    def probe(self,seed,count):
        s=self.sign; r=self.r
        for u in qmc.Sobol(8,seed=seed).random_base2(count):
            z=self.z+r*(.2-1.3*u[0]);x=self.x+self.direction*r*(-.45+1.95*u[1])
            # Sample a cone aimed inwards, allowing both axial and oblique entries.
            rise=.15+.8*u[2]
            skew=self.direction*(.9*u[3]-.15)
            outside=self.tool_length*(.75-.24*u[4])
            b=.48*(u[5]-.5)
            roll=self.direction*s*(pi/3 if u[6]<.5 else -2*pi/3)
            axis=(-skew,-s,rise)
            a=self.inverse(x+outside*skew,outside,z-outside*rise,b,axis,roll)
            if a is None:continue
            w=a.copy();w[4]=0.
            if not self.allowed(a) or not self.allowed(w) or not self.edge(w,a,.14):continue
            if s*(self.m.process_point(a)[2][1]-self.surface)>0:continue
            for bend in [.0,.15,-.15]:
                d=outside*(.35+.3*u[7])
                v=self.inverse(x+d*skew,d,z-d*rise+bend*r,b,axis,roll)
                if v is not None and self.allowed(v) and self.edge(a,v,.04):
                    yield [w,a,v]
                    break

    def outside(self,start):
        """Fold outside the longer free end and transfer along the rail."""
        s=self.sign
        # When the aperture is approached from the opposite rail end, first
        # fold on that end. A shorter rail may not allow the usual long sweep.
        if self.direction<0 or self.front:
            ends=self.xb+self.m.rail_sign*np.asarray([self.lo[0],self.hi[0]])
            index=np.argmin(ends) if self.direction>0 else np.argmax(ends)
            at=start.copy()
            at[0]=(self.lo[0],self.hi[0])[index]
            if not self.allowed(at) or not self.edge(start,at,.06):
                return
            for angle in [2.87,2.74,2.47]:
                for bend in [-.58,-.4,-.24,-.09,.0]:
                    for j3 in [.5,-.05,1.1]:
                        end=np.array([at[0],self.aim(pi-angle),bend,j3,0.,0.,0.])
                        if self.allowed(end) and self.edge(at,end,.06):
                            return [start,at,end] if not np.array_equal(at,start) else [start,end]
            return
        end,near=sorted((self.lo[0],self.hi[0]), key=lambda e:-self.m.rail_sign*e)
        side=self.hi[1] if s>0 else self.lo[1]
        for b in [-.12,-.19,-.06,.0,.06]:
            pre=np.array([end,0.,self.lo[2]*(-b),self.hi[3]*.995,
                          .1*s,self.hi[5]*.99,0.])
            aim=pre.copy();aim[1]=side*.997
            final=aim.copy();final[0]=near
            final[2:4]=[-.05,.2];final[5]=0.
            if not all(self.allowed(q) for q in (pre,aim,final)):continue
            if not self.edge(start,pre,.1):continue
            if not self.edge(pre,aim,.06):continue
            if not self.edge(aim,final,.06):continue
            return [start,pre,aim,final]
        return None

    def shaft(self,a,b,x,z,turn,pitch):
        rho=self.distance/abs(sin(a))
        t=rho-self.offset-self.length*sin(b)
        dz=self.height+self.length*cos(b)-z
        reach=hypot(t,dz)
        if t<=0 or reach<self.rise:return
        beta=atan2(dz,t)+asin(self.rise/reach)
        q=np.array([(x+rho*cos(a)-self.xb)/self.m.rail_sign,a,b,beta-b,turn,pitch,0.])
        if ((q>=self.lo)&(q<=self.hi)).all():return q

    def alignment(self):
        # Intersect the forearm centreline with the selected aperture plane.
        radius=self.r
        fraction=self.distance/(self.offset+self.forearm)
        if not 0<fraction<1:return
        first=asin(fraction)+radius/self.length
        last=pi*.44
        for i in [-.25,-.4,-.1,.0,.15,-.6]:
            for j in [-.35,-.25,-.15,.0,-.5]:
                for b in [-.02,.04,.08,.0]:
                    for turn,pitch in [(1.25,-.6),(.6,.15),(1.5,0.),(.1,.4)]:
                        seq=[]
                        for theta in np.linspace(first,last,max(3,int((last-first)/.05)+2)):
                            q=self.shaft(self.aim(theta),b,self.x+self.direction*i*radius,self.z+j*radius,
                                         self.direction*self.sign*turn,pitch)
                            if not self.allowed(q):break
                            seq.append(q)
                        else:
                            if all(self.edge(a,c,.035)for a,c in zip(seq,seq[1:])):
                                yield seq

    def connect(self,start,seed,budget,n=10,report=None):
        approach=self.outside(start)
        if report:report('outside',self.calls,bool(approach))
        if not approach:return
        arrivals=[]
        for entry in self.probe(seed,13):
            if not self.edge(approach[-1],entry[0],.08):continue
            if not self.edge(entry[0],entry[1],.025) or not self.edge(entry[1],entry[2],.018):continue
            neutral=entry[-1].copy()
            neutral[6]=0.
            if self.allowed(neutral) and self.edge(entry[-1],neutral,.045):
                entry.append(neutral)
            arrivals.append(entry)
            if len(arrivals)>=n:break
        if report:report('entry',self.calls,len(arrivals))
        if not arrivals:return
        lanes=[]
        for seq in self.alignment():
            lanes.append(seq)
            if len(lanes)>=6:break
        if report:report('lanes',self.calls,len(lanes))
        if not lanes:return
        net=OnlineAirRanker()
        def log(data):
            if report and (data['calls']%1000<100 or data['joined']):
                report('extend',self.calls,data['closest'])
        result=extend_air_frontiers([x[-1]for x in arrivals],[x[0]for x in lanes],arm=self.m,
            check_static=lambda q:self.allowed(np.asarray(q)),weights=net,budget=budget,seed=seed,progress=log)
        if not result['joined']:
            return self._through_rim(approach,arrivals,lanes,299,3200,report)
        i,j=result['roots']
        a,b=result['paths']
        nodes=approach+arrivals[i][:-1]+[np.asarray(u)for u in a[::-1]+b[1:]]+lanes[j][1:]
        return nodes,net.ranked,net.changed

    def middle(self):
        # Horizon where the wrist passes the side plane. Sample physical
        # states on both sides of the lip, including wrist yaw and pitch.
        a0=asin(self.distance/(self.offset+self.forearm))
        keep=[]
        for u in qmc.Sobol(6,seed=91).random_base2(11):
            theta=a0+self.r/self.forearm*(u[0]*1.6-.7)
            q=self.shaft(self.aim(theta),u[1]*.26-.16,self.x+self.direction*(1.5*u[2]-.35)*self.r,
                         self.z+self.r*(u[3]*.9-.8),self.sign*self.direction*(1+u[4]*.7),-1.6+.9*u[5])
            if self.allowed(q):
                keep.append(q)
                if len(keep)>=32:break
        return keep

    def _through_rim(self,approach,arrivals,lanes,seed,budget,report):
        way=self.middle()
        if not way:return
        net=OnlineAirRanker()
        def grow(left,right):
            def show(row):
                if report and (row['calls']%1000<100 or row['joined']):report('throat',self.calls,row['closest'])
            v=extend_air_frontiers(left,right,arm=self.m,check_static=lambda q:self.allowed(np.array(q)),
                                   weights=net,budget=budget,seed=seed,progress=show)
            if not v['joined']:return
            a,b=v['paths']
            return v['roots'],[np.array(q) for q in a[::-1]+b[1:]]
        reached=grow([a[-1]for a in arrivals],way)
        if not reached:return
        (i,j),path=reached
        arrival=approach+arrivals[i][:-1]+path
        progress=grow(arrival[-min(len(path),16):],[c[0]for c in lanes])
        if not progress:return
        (k,h),res=progress
        return arrival[:len(arrival)-min(len(path),16)+k]+res+lanes[h][1:],net.ranked,net.changed


def wrist_seeds(p,curves,limit,solved,*,upper_seed=None,power=None):
    """Propose ordered strokes. Supply upper_seed for high sidewall targets."""
    m=p.m
    upper=upper_seed is not None
    ref=p.x+p.direction*p.tool_length
    work=sorted(curves,key=lambda k:abs(np.mean(curves[k],axis=0)[0]-ref))
    knots=[(k,len(curves[k])//2)for k in work[:limit]]
    targets=np.asarray([curves[k][j]for k,j in knots],float)
    if not len(knots):return
    for u in qmc.Sobol(5,seed=upper_seed if upper else 317).random_base2(power if power is not None else (10 if upper else 9)):
        if upper:
            x=p.x+p.direction*p.r*(1.8*u[0]-.42)
            z=p.z+p.r*(.48-1.12*u[1])
            beta=p.sign*(pi/2+p.direction*(u[2]*.42-.08))
            bend=u[3]*.41-.055
        else:
            x=p.x+p.direction*p.r*(1.35*u[0]-.25)
            z=p.z+p.r*(.1-.72*u[1])
            beta=p.sign*(pi/2+p.direction*u[2]*.53)
            bend=u[3]*.54+.12
        q=p.shaft(beta,bend,x,z,0.,0.)
        if q is None:continue
        T=m.transforms(q)[3];w=T[:3,:3]@m.pivots[4]+T[:3,3]
        size=np.linalg.norm((m.mount[:3,:3]@(m.physical_tip+m.virtual_extension_m*m.spray_axis)+m.mount[:3,3])-m.pivots[4])
        cost=abs(np.linalg.norm(targets-w,axis=1)-size)
        for i in cost.argsort()[:8 if upper else 5]:
            if cost[i]>(.049 if upper else .095):break
            k,j=knots[i]
            if k in solved:continue
            d=T[:3,:3].T@(targets[i]-w)
            q[4]=atan2(d[1],-d[2]);q[5]=atan2(hypot(*d[1:]),d[0])
            if abs(q[4])>pi*.5:q[4]-=np.sign(q[4])*pi;q[5]*=-1
            q[6]=pi*(2*u[4]-1)
            if not ((p.lo<=q)&(q<=p.hi)).all():continue
            yield k,j,q.copy()


def strokes(p,curves,limit,cap=3,*,upper_seed=None):
    solved=set()
    m=p.m
    for k,j,q in wrist_seeds(p,curves,limit,solved,upper_seed=upper_seed):
        pose=follow_target(m,q,curves[k][j],iterations=12)
        if not p.allowed(pose):continue
        seed=dict(goal=j,q=pose)
        stage=follow_seed(m,curves[k],seed,lambda q:.0012 if p.allowed(q) else -1.,clearance_cap=.0012)
        if stage['failed'] is None:
            solved.add(k)
            yield k,dict(q7=stage['q7'],source_u=stage['u'])
            if len(solved)>=cap:return


def shorten(way,valid):
    out=[way[0]]
    keep=0
    while keep<len(way)-1:
        a=way[keep]
        for j in range(len(way)-1,keep,-1):
            b=way[j]
            d=abs(b-a)
            if not all(valid(a+(b-a)*f) for f in (.5,.25,.75,.9,.1)):continue
            n=max(2,int(np.ceil(max(d[0]/.003,max(d[1:])/.007))))
            if all(valid(a+(b-a)*f)for f in np.arange(1,n)/n):
                out.append(b)
                keep=j
                break
        else:
            return
    return out

def window_entry(opening,plane):
    """Make a bounded entry_solver for glueplan.fleet_repair.recover_missing.

    Bind one opening for a group on the same vehicle side. The callback
    accepts a single robot and outlet. It can only propose a bridge.
    """
    def solve(path,modes,*,arm,clearance,weights,budget,progress=None,
              geometry=None,gates=(),margin=.001,seed=299):
        ids=dry_indices(path)
        if not len(ids) or not modes or budget<1:
            return None
        if len({(v['robot'],v['tool'])for v in modes})!=1:
            raise ValueError('One arm and one outlet required')
        index=int(ids[0])
        start=np.array(path['q7'][index],float)
        used=0
        def valid(q):
            nonlocal used
            if used>=budget:
                raise _Spent()
            used+=1
            return clearance(q)>=margin
        def report(hit=None):
            result=dict(task=modes[0]['task'],calls=used,escapes=0,joined=False,
                        closest=None,method='window_entry')
            if hit:
                result.update(hit)
            if progress:
                progress(result.copy())
            return result
        portal=Portal(arm,opening,plane,lambda q:valid(q) and
                      arm.process_point(q)[2][-1]>arm.base_zero[2,3]+.07)
        try:
            res=portal.connect(start,64,2200)
            if not res:
                return report()
            nodes,ranked,changed=res
            choices=[(i,j,q)for i,v in enumerate(modes)for j,q in enumerate(v['process']['q7'])]
            if not choices or used>=budget:
                return report()
            portal.check=valid
            tail=min(8,len(nodes))
            v=extend_air_frontiers(nodes[-tail:],[z[-1]for z in choices],arm=arm,
                    check_static=lambda q:portal.allowed(np.asarray(q)),weights=weights,
                    budget=min(4800,budget-used),seed=seed)
            if not v['joined']:
                return report(dict(closest=v['closest'],escapes=v['escapes']))
            i,j=v['roots']
            left,right=v['paths']
            mode,k,_=choices[j]
            chain=nodes[:len(nodes)-tail+i]+left[::-1]+right[1:]
            points=np.asarray([q for l,q in enumerate(chain)if not l or not np.array_equal(chain[l-1],q)])
            cut=shorten(points,portal.allowed)
            if cut is None:
                return report()
            bridge=dict(index=index,u=modes[mode]['process']['source_u'][k],
                        via=[q.tolist()for q in cut[1:-1]])
            return report(dict(joined=True,closest=0.,escapes=v['escapes'],index=index,
                               mode_index=mode,task=modes[mode]['task'],process_index=k,
                               bridge=bridge,entry_ranked=ranked,entry_changed=changed))
        except _Spent:
            return report()
    return solve
