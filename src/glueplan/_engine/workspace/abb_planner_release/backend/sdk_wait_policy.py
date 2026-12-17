"""Learned action priority and CAD feedback on the full interval between adjacent holds."""
from pathlib import Path
import numpy as np


def sections(vertices, count=14):
    """Cover successive slices of one rigid part with coarse spheres."""
    vertices=np.asarray(vertices,dtype=float)
    axis=np.linalg.eigh(np.cov(vertices.T))[1][:,-1]
    x=vertices@axis
    bins=np.searchsorted(np.linspace(x.min(),x.max(),count+1)[1:-1],x)
    centers=[]; radii=[]
    for i in np.unique(bins):
        v=vertices[bins==i]
        center=(v.min(0)+v.max(0))*.5
        centers.append(center)
        radii.append(np.sqrt(np.max(np.sum((v-center)**2,axis=1))))
    return np.array(centers),np.array(radii)


def local_features(poses, moving, peer, margin=.007):
    """Rigid-transform invariant channels for each sample of a proposed time shift."""
    (p,r),(q,s)=moving,peer
    poses=np.asarray(poses)
    shape=poses.shape[:-3]
    a,b=poses.reshape(-1,2,3,4).transpose(1,0,2,3)
    c=p@a[:,:,:3].transpose(0,2,1)+a[:,None,:,3]
    d=q@b[:,:,:3].transpose(0,2,1)+b[:,None,:,3]
    diff=c[:,:,None]-d[:,None]
    dist=np.sqrt(np.sum(diff*diff,axis=-1))
    width=r[:,None]+s[None,:]+margin
    gap=dist-width
    flat=gap.reshape(len(a),-1)
    i,j=np.unravel_index(flat.argmin(1),width.shape)
    ix=np.arange(len(a)),i,j
    size=width[i,j]
    direction=diff[ix]/np.maximum(dist[ix][:,None],1e-9)
    def axis(x):
        v=x[:,-1]-x[:,0]
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
    u,v=axis(c),axis(d)
    # Axes have no canonical sign. Use unsigned angular coordinates.
    dot=lambda x,y: np.abs(np.sum(x*y,axis=1))
    third=np.partition(flat,min(2,flat.shape[1]-1),axis=1)[:,min(2,flat.shape[1]-1)]
    observations=np.column_stack([gap[ix]/size,(third-gap[ix])/size,
        np.abs(r[i]-s[j])/size,margin/size,dot(u,v),dot(direction,u),dot(direction,v),
        np.abs(2*i+1-len(p))/len(p),np.abs(2*j+1-len(q))/len(q)])
    return observations.reshape(*shape,-1)


def point_logits(weights, features):
    """Evaluate the frozen temporal Conv1D branch without a torch dependency."""
    x=np.clip((features-weights['mu'])/weights['scale'],-5.,5.).astype('f')
    w1,w2,w3=[weights[str(i)+'_weight'] for i in (0,2,4)]
    x=np.maximum(0., x@w1[:,:,0].T+weights['0_bias'])
    padded=np.pad(x,((0,0),(1,1),(0,0)))
    temporal=sum(padded[:,i:i+x.shape[1]]@w2[:,:,i].T for i in range(3))
    x=np.maximum(0.,temporal+weights['2_bias'])
    logits=x@w3[:,:,0].T+weights['4_bias']
    return logits[:,:,0]


def predict(weights, features):
    return -np.logaddexp.reduce(-point_logits(weights, features),axis=1)


def reservation_scores(weights, features):
    """Keep the action score, reuse point logits to choose CAD query times.

    Only the first and last positions in a seven-sample window see padding.
    Every interior position has its complete receptive field, as in a single
    pass over the full sequence.
    """
    width = len(weights['offsets'])
    data = np.lib.stride_tricks.sliding_window_view(features, width, axis=1).transpose(0,1,3,2)
    logits = point_logits(weights, data.reshape(-1, width, features.shape[-1]))
    logits = logits.reshape(len(features), -1, width)
    scores = -np.logaddexp.reduce(-logits, axis=2).max(axis=1)
    points = np.concatenate((logits[:,0,:-1], logits[:,1:,-2], logits[:,-1:,-1]), axis=1)
    return scores, np.argsort(points, axis=1, kind='stable')


def rank(scores,delta_s,cutoff):
    """First try predicted clear actions by cost, then probe all other actions by score."""
    scores=np.asarray(scores)
    skipped=scores<cutoff
    return np.lexsort((-scores,np.where(skipped,0.,np.abs(delta_s)),skipped))


def _moved(change,t):
    l,h=change['begin_s'],change['end_s']
    return min(h,max(l,t-change['delta_s'])) if l<=t<=h else t


def learned_order(choices,screen,state,ends,oracle,weights):
    """Score the minimum predicted clearance of sliding seven-sample windows."""
    center=screen['time_s']
    a,b=screen['pair']
    parts=screen.get('limiting_parts')
    if not choices or not parts or len(parts)!=2:
        return choices
    bodies=dict(zip((a,b),parts))
    offsets=weights['offsets']
    h=len(offsets)//2
    step=float(offsets[h+1])
    times=center+step*np.arange(-15,16)
    scores=np.full(len(choices),-np.inf)
    priority=[None]*len(choices)
    shapes={}
    cache={}
    def at(r,t):
        t=min(ends[r],max(0.,t))
        key=(r,float(t))
        if key not in cache:
            pose=oracle.pose(r,state(r,t))
            obj=next((v for v in pose.parts if v.name==bodies[r]),None)
            if obj is None or obj.part.mesh is None:
                return None
            part=id(obj.part)
            if part not in shapes:
                shapes[part]=sections(obj.part.mesh[0])
            cache[key]=(obj.transform[:3],part)
        return cache[key]
    for moving,peer in ((a,b),(b,a)):
        ids=[i for i,change in enumerate(choices) if change['robot_id']==moving]
        if not ids:
            continue
        fixed=[at(peer,t)for t in times]
        samples=[]
        moving_shape=None
        if any(p is None for p in fixed):
            return choices
        for i in ids:
            changed=[at(moving,_moved(choices[i],t))for t in times]
            if any(p is None for p in changed):
                return choices
            if any(x[1]!=changed[0][1] or y[1]!=fixed[0][1] for x,y in zip(changed,fixed)):
                return choices
            if moving_shape is not None and moving_shape!=changed[0][1]:
                return choices
            moving_shape=changed[0][1]
            samples.append([[x[0],y[0]] for x,y in zip(changed,fixed)])
        shape=shapes[changed[0][1]],shapes[fixed[0][1]]
        data=local_features(np.array(samples),*shape,margin=oracle.threshold)
        scores[ids],ordered=reservation_scores(weights,data)
        for i,indices in zip(ids,ordered):
            priority[i]=(indices-len(times)//2).tolist()
    # If no action reaches the trained threshold, prioritize the shortest
    # shift and use the model only to choose between equal-cost actions.
    delta=[e['delta_s'] for e in choices]
    order=rank(scores,delta,float(weights['cutoff'])) if max(scores)>=float(weights['cutoff']) else np.lexsort((-scores,np.abs(delta)))
    return [dict(choices[i],predicted_score=float(scores[i]),priority_offsets=priority[i])for i in order]


def _priority_probes(change, remembered, center, other, step):
    """Revisit fixed and transported encounter times on the original clock."""
    from math import ceil, floor
    priority=change.get('priority_offsets')
    shift=change['delta_s']
    if not priority:
        yield center,other,'center_probe'
    for t,peer,_ in reversed(remembered):
        yield t,peer,'repeated_witness'
    for _,peer,progress in [*reversed(remembered),(center,other,center)]:
        yield round((progress+shift)/step)*step,peer,'progress_probe'
    for previous,peer,_ in reversed(remembered):
        for index in (round(previous/step)-1,round(previous/step)+1):
            yield index*step,peer,'neighbor_probe'
    for offset in priority or ():
        yield center+.05*offset,other,'priority_probe'
    # Extend the probe band by one shift around the old and new anchors.
    # A sparse pass can reject a move, never certify a clear interval.
    radius=abs(shift)
    if radius>.75:
        left=ceil(max(change['begin_s'],center+min(0.,shift)-radius)/step)
        right=floor(min(change['end_s'],center+max(0.,shift)+radius)/step)
        stride=max(2,round(max(0,right-left)**.5))
        for index in range(left,right+1,stride):
            yield index*step,other,'span_probe'


def check_changed_interval(change,screen,state,ends,oracle,memory,*,deadline_s,step=.025):
    """Early rejection from a newly measured conflict, never from a model score."""
    from math import ceil, floor
    from time import perf_counter
    r=change['robot_id']
    a,b=screen['pair']
    other=b if a==r else a
    center=screen['time_s']
    l,h=change['begin_s'],change['end_s']
    calls=0
    def query(t,peer):
        nonlocal calls
        calls+=1
        qa=state(r,min(ends[r],_moved(change,t)))
        qb=state(peer,min(ends[peer],t))
        if len(oracle.results)>25000:
            oracle.results.clear()
        result=oracle(r,qa,peer,qb) if r<peer else oracle(peer,qb,r,qa)
        if result['status']!='clear':
            return dict(status=result['status'],robot=r,peer=peer,time_s=t,
                        lower_bound_m=result['lower_bound_m'],queries=calls)
    if perf_counter()>=deadline_s:
        return dict(status='pending',queries=0)
    remembered=memory.setdefault(r,[])
    known=set()
    for t,peer,kind in _priority_probes(change,remembered,center,other,step):
        if not l<=t<=h or (t,peer) in known:
            continue
        if perf_counter()>=deadline_s:
            return dict(status='pending',queries=calls)
        hit=query(t,peer)
        known.add((t,peer))
        if hit:
            if kind!='repeated_witness' and (t,peer)!=(center,other):
                remembered.append((t,peer,_moved(change,t)))
            hit[kind]=True
            return hit
    grid={k*step for k in range(ceil(l/step),floor(h/step)+1)}
    grid.update((l,h))
    grid.update(center+.05*i for i in range(-15,16) if l<=center+.05*i<=h)
    peers=[other]+[p for p in ends if p not in (r,other)]
    for t in sorted(grid,key=lambda t:(abs(t-center),t)):
        if perf_counter()>=deadline_s:
            return dict(status='pending',queries=calls)
        for peer in peers:
            if (t,peer) in known:
                continue
            hit=query(t,peer)
            if hit:
                remembered.append((t,peer,_moved(change,t)))
                return hit
    return dict(status='interval_screen_clear',queries=calls)

def order_moves(choices,screen,state,ends,oracle):
    if len(choices)<2 or not screen.get('limiting_parts'):
        return choices
    path=Path(__file__).with_name('neural_temporal')/'shift_priority.npz'
    with np.load(path,allow_pickle=False) as data:
        return learned_order(choices,screen,state,ends,oracle,dict(data))

