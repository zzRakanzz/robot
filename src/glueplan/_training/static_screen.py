"""Static screening for one registered SDK vehicle, rebuilt from this input only."""
import os
from pathlib import Path

import numpy as np
import geometry as g
import ctypes as C
lib=C.CDLL(str(Path(__file__).with_name('separation.dll' if os.name=='nt' else 'separation.so')))
pointer=C.c_void_p
integer=C.c_int
class Model(C.Structure):
    _fields_=[(k,pointer)for k in ['v','f','index','boxes']]+[('used',integer),('cap',integer)]
lib.setup.argtypes=[C.POINTER(Model),integer]
lib.separated.argtypes=[C.POINTER(Model),C.POINTER(Model),pointer,C.c_double,pointer]

def tree(vertices,faces):
    e=Model()
    e.V=np.ascontiguousarray(vertices,dtype=np.float64)
    if (e.V.ndim!=2 or e.V.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3 or
        not len(faces) or not np.issubdtype(faces.dtype,np.integer) or
        not np.isfinite(e.V).all() or faces.min()<0 or faces.max()>=len(e.V)
        or max(len(e.V),len(faces))>=2**30):
        raise ValueError("Invalid indexed triangle data")
    e.F=np.ascontiguousarray(faces,dtype=np.int32)
    e.I=np.empty(len(faces),dtype=np.int32)
    e.cap=max(256,int(len(faces)*.48))
    e.B=np.empty(e.cap*lib.node_bytes(),dtype=np.uint8)
    e.v,e.f,e.index,e.boxes=[v.ctypes.data for v in (e.V,e.F,e.I,e.B)]
    if lib.setup(e,len(faces))<=0:
        raise ValueError('Vehicle spatial index failed')
    return e


def body_models():
    for n in ('chassis','frame','doors'):
        with np.load(g.VEHICLE_DIR/(n+'.npz'),allow_pickle=False) as src:
            yield n,tree(src['vertices'],src['faces'])

def parts():
    parts=[]
    for name in (*g.PRIMARY,*g.AUXILIARY,g.TOOL):
        logos=g.LOGOS.get(int(name[-1]),()) if name in g.PRIMARY[1:] else ()
        parts.append(g._cad_part(name,[g.ROOT/'cad/meshes'/(tag+'.obj') for tag in (name,*logos)]))
    return g.StationGeometry(parts,[])
def split_long(v,f,limit=.06):
    tris=v[f]
    if np.ptp(tris,axis=1).max()<=limit:return tree(v,f)
    pieces=[]
    while len(tris):
        span=np.ptp(tris,axis=1).max(axis=1)
        pieces.append(tris[span<=limit])
        tri0=tris[span>limit]
        if not len(tri0):break
        edge=tri0-np.roll(tri0,-1,axis=1)
        j=(edge**2).sum(2).argmax(1)
        i=np.arange(len(j))
        a,b,c=tri0[i,j],tri0[i,(j+1)%3],tri0[i,(j+2)%3]
        mid=(a+b)/2
        tris=np.concatenate([np.stack([a,mid,c],axis=1),np.stack([mid,b,c],axis=1)])
    v=np.concatenate(pieces).reshape(-1,3)
    return tree(v,np.arange(len(v),dtype=np.int32).reshape(-1,3))
class Static:
    def __init__(self,z):
        self.models=list(body_models())
        self.body=z
        self.trees=[(split_long(*p.mesh) if p.name in ('LINK04','LINK03','NOZZLE_F2') else tree(*p.mesh))for p in z.parts]
        self.order=list(range(len(self.trees)))
        self.hit=np.zeros(2,dtype=np.int32)
        self.pairs=[(i,j) for i,p in enumerate(z.parts)for j,w in enumerate(z.parts)if j>i and frozenset((p.name,w.name))not in g.SELF_EXCLUSIONS]
        self.calls=0
    def tool_free(self,transform,margin=.001):
        """Pre-screen only the mounted nozzle before solving the seven axes."""
        i=next(i for i,part in enumerate(self.body.parts) if part.name=='NOZZLE_F2')
        return self.body_contact(i,transform,margin,True) is None

    def body_contact(self,i,transform,margin,shift):
        tf=np.ascontiguousarray(transform,np.float64)
        limit=margin+g.NUMERICAL_GUARD_M
        robot=self.trees[i]
        for name,m in self.models:
            if lib.separated(robot,m,tf.ctypes.data,limit+(.001 if shift else 0),self.hit.ctypes.data):continue
            if shift:
                t=tf.copy()
                for off in (0.,-.001,.001):
                    t[1,3]=tf[1,3]-off
                    if not lib.separated(robot,m,t.ctypes.data,limit,self.hit.ctypes.data):
                        break
                else:continue
            return name

    def reason(self,a,q,margin=.001,shift=True,own=True):
        self.calls+=1
        pose=self.body.pose(a,q)
        if own:
            lo,hi=pose.bounds
            limit=margin+g.NUMERICAL_GUARD_M
            close=np.all(lo[:,None,:]-hi<=limit,axis=2)
            for i,j in self.pairs:
                if close[i,j] and close[j,i]:
                    first,second=pose.parts[i],pose.parts[j]
                    t,u=first.transform,second.transform
                    rel=np.eye(4)
                    rel[:3,:3]=u[:3,:3].T@t[:3,:3]
                    rel[:3,3]=u[:3,:3].T@(t[:3,3]-u[:3,3])
                    if not lib.separated(self.trees[i],self.trees[j],rel.ctypes.data,limit,self.hit.ctypes.data):
                        return ('self',first.name+'-'+second.name)
        for i in self.order:
            part=pose.parts[i]
            name=self.body_contact(i,part.transform,margin,shift)
            if name is not None:
                if self.order[0]!=i:
                    self.order.remove(i);self.order.insert(0,i)
                return (part.name,name)
        return None
