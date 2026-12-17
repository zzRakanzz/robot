"""Station-local decision networks. One checkpoint, no pose or route cache."""
import json
from pathlib import Path
import numpy as np


def _net(m,X):
    x=np.clip((np.asarray(X)-m['center'])/m['spread'],-4.,4.)
    h=np.tanh(x@m['W']+m['b'])
    if 'attention' not in m:return x,h,None,h
    a=h@m['attention']
    alpha=np.exp(a-a.max(axis=-1,keepdims=True))
    alpha/=alpha.sum(axis=-1,keepdims=True)
    return x,h,alpha,(h*alpha[...,None]).sum(axis=-2)


def rank(model,X):
    return _net(model,X)[-1]@model['v']+model['c']


def learn(X,y,previous=None,steps=100):
    """Full-batch class-balanced cross entropy. A sequence uses temporal pooling."""
    y=np.asarray(y,float)
    if min(y.sum(),len(y)-y.sum())<3:return None
    X=np.asarray(X,float)
    if previous is None:
        z=X.reshape(-1,X.shape[-1])
        rng=np.random.default_rng(5701)
        m=dict(center=z.mean(0),spread=z.std(0).clip(.05),
               W=rng.normal(0.,1./np.sqrt(z.shape[1]),(z.shape[1],12)),
               b=np.zeros(12),v=rng.normal(0.,1./np.sqrt(12),12),c=np.array(0.))
        if X.ndim==3:m['attention']=rng.normal(0.,.1,12)
    else:
        m={k:np.array(v,copy=True)for k,v in previous.items()}
    w=np.where(y>0,.5/y.sum(),.5/(len(y)-y.sum()))
    for _ in range(steps):
        x,h,a,z=_net(m,X)
        logits=z@m['v']+m['c']
        d=w*(1./(1.+np.exp(-np.clip(logits,-50.,50.)))-y)
        grad=d[:,None]*m['v']
        if a is not None:
            de=a*((h-z[:,None,:])*grad[:,None,:]).sum(-1)
            grad=a[:,:,None]*grad[:,None,:]+de[:,:,None]*m['attention']
            m['attention']-=.12*((de[:,:,None]*h).sum((0,1))+.003*m['attention'])
        dh=(grad*(1.-h*h)).reshape(-1,12)
        m['W']-=.12*(x.reshape(-1,x.shape[-1]).T@dh+.003*m['W'])
        m['b']-=.12*dh.sum(0)
        m['v']-=.12*(z.T@d+.003*m['v'])
        m['c']-=.12*d.sum()
    return m


class Learning:
    """Only an explicit continuation imports weights from an identical installation."""
    heads=('allocation','recovery','coordination')
    def __init__(self,folder,identity,prior=None,model_dir=None):
        self.folder=Path(folder)
        self.identity=identity
        self.models={}
        self.cache={k:[]for k in self.heads}
        self.revisions=dict.fromkeys(self.heads,0)
        self.observed=dict.fromkeys(self.heads,0)
        self.pending=dict.fromkeys(self.heads,0)
        self.stats={k:dict(scored=0,changed=0)for k in self.heads}
        self.library=None
        if model_dir is not None:
            if prior is not None:raise ValueError('Choose one weight source')
            if len(identity)!=64 or any(v not in '0123456789abcdef' for v in identity):
                raise ValueError('Expected a station SHA-256 identity')
            self.library=Path(model_dir)/identity/'weights.npz'
            if self.library.is_file():prior=self.library
        if prior is not None:
            with np.load(prior,allow_pickle=False)as f:
                if str(f['identity'])!=identity:raise ValueError('Different station identity')
                for name in self.heads:
                    prefix=name+'__'
                    state={k[len(prefix):]:f[k]for k in f.files if k.startswith(prefix)}
                    if state:self.models[name]=state
                    self.revisions[name]=int(f[name+'_revision'])
        self.start=dict(self.revisions)

    def save(self):
        payload=dict(identity=self.identity)
        for name in self.heads:
            payload[name+'_revision']=self.revisions[name]
            for k,v in self.models.get(name,{}).items():payload[name+'__'+k]=v
        tmp=self.folder/'weights.writing'
        with tmp.open('wb')as sink:np.savez(sink,**payload)
        tmp.replace(self.folder/'weights.npz')
        status=dict(identity=self.identity,previous=self.start,revision=self.revisions,
                    observations=self.observed,decisions=self.stats)
        if self.library is not None and self.models and self.revisions!=self.start:
            self.library.parent.mkdir(parents=True,exist_ok=True)
            temp=self.library.with_suffix('.writing')
            temp.write_bytes((self.folder/'weights.npz').read_bytes())
            temp.replace(self.library)
        tmp=self.folder/'training.writing'
        tmp.write_text(json.dumps(status,allow_nan=False,indent=1),encoding='utf8')
        tmp.replace(self.folder/'training.json')

    def observe(self,name,x,passed):
        self.cache[name].append((np.asarray(x,float),float(passed)))
        self.observed[name]+=1
        self.pending[name]+=1
        if name=='recovery' and self.pending[name]>=64:self.fit(name)

    def fit(self,name):
        if not self.pending[name]:return
        before=self.models.get(name)
        recent=self.cache[name][-2048:]
        X,y=zip(*recent)
        fitted=learn(X,y,before,steps=100 if before is None else 25)
        self.cache[name]=recent
        self.pending[name]=0
        if fitted is not None:
            self.models[name]=fitted
            self.revisions[name]+=1
        self.save()

    def joins(self,options,curve,arm,speeds):
        from glueplan.human_turn import human_turn_scores
        if not options:return []
        p=human_turn_scores(curve)
        bounds=arm.axis_bounds
        centres=bounds.mean(axis=1)
        ranges=np.ptp(bounds,axis=1).clip(1.e-6)
        xyz=np.asarray(curve)
        ds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
        arc=np.cumsum(ds)/ds.sum()
        X=[]
        for a,b,item in options:
            u=item['bridge']['u']
            j=min(len(p)-1,int(np.searchsorted(arc,u)))
            d=abs(a-b)/speeds
            X.append(np.r_[abs(a-b)/ranges,abs(b-centres)/ranges,
                           u,p[j],p[j]*max(d[4:]),max(d)])
        out=list(zip(options,X))
        model=self.models.get('recovery')
        if model is not None and len(out)>1:
            order=np.argsort(-rank(model,X),kind='stable')
            self.stats['recovery']['scored']+=1
            self.stats['recovery']['changed']+=int(order[0]!=0)
            out=[out[i] for i in order]
        return out


class Coordination:
    """Learn paired command history from proximity observations, not task IDs."""
    def __init__(self,state,arms):
        self.state=state
        self.arms=arms

    def history(self,paths,r,s,t,u):
        states=[]
        lateral=[]
        for robot,time in ((r,t),(s,u)):
            arm=self.arms[robot]
            path=paths[robot]
            times=np.asarray(time).reshape(-1,1)-.30-np.arange(7,-1,-1)*.05
            q=np.stack([np.interp(times,path['time_s'],v)for v in np.array(path['q7']).T],axis=-1)
            bounds=arm.axis_bounds
            states.append((q-bounds.mean(1))/np.ptp(bounds,axis=1).clip(1.e-6))
            lateral.append(arm.base_zero[0,3]+arm.rail_sign*q[...,0])
        gap=lateral[0]-lateral[1]
        side=abs(self.arms[r].base_zero[1,3]-self.arms[s].base_zero[1,3])
        return np.concatenate([*states,gap[...,None],np.full((*gap.shape,1),side)],axis=2)

    def collect(self,paths,pair,ta,tb,near):
        # Sample both classes within each pair. Include far pairs at low weight.
        rng=np.random.default_rng(713)
        for value,size in ((True,96),(False,96 if near.any() else 16)):
            index=np.flatnonzero(near if value else ~near)
            if not len(index):continue
            i,j=np.unravel_index(rng.choice(index,min(size,len(index)),replace=False),near.shape)
            for x in self.history(paths,*pair,ta[i],tb[j]):
                self.state.observe('coordination',x,value)

    def hints(self,clock):
        model=self.state.models.get('coordination')
        if model is None:return
        if not clock.switches:return
        if clock is not getattr(self,'_clock',None):
            # Each region has fixed progress boundaries across repairs of
            # this clock. Reuse histories but score with the current model.
            self._clock=clock
            self._last=None
            states=[]
            for (r,s,key) in clock.switches:
                ta,tb,ids=clock.labels[r,s]
                i,j=np.nonzero(ids==key)
                a,b=ta[i].max(),tb[j].max()
                states.append(self.history(clock.paths,r,s,[a+clock.padding,ta[i].min()],
                               [tb[j].min(),b+clock.padding]))
            self._histories=np.concatenate(states)
        risks=rank(model,self._histories).reshape(-1,2)
        order=risks[:,0]<=risks[:,1]
        if self._last is not None:
            self.state.stats['coordination']['changed']+=int(np.count_nonzero(order!=self._last))
        self._last=order
        for flag,value in zip(clock.switches.values(),order):
            clock.model.add_hint(flag,int(value))
        self.state.stats['coordination']['scored']+=len(risks)
        self.state.save()

    def contact(self,proposed,fail):
        r,s=fail['pair']
        time=fail['time_s']
        x=self.history(proposed,r,s,[time],[time])[0]
        self.state.observe('coordination',x,True)
