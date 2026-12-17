"""Seven-axis proposals from the current CAD shoulder/elbow and spherical wrist.

The free variables are E1 and roll about the required RAPID spray axis.
All returned branches require the original whole-station narrow-phase checks.
"""
import warnings
import numpy as np
from scipy.spatial.transform import Rotation

def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi

class AnalyticArm:
    def __init__(self,arm):
        self.arm=arm;self.base=arm.base_zero[:3,:3]
        self.w=arm.pivots[4]
        if not np.allclose(arm.axes,[[0,0,1],[0,1,0],[0,1,0],[1,0,0],[0,1,0],[1,0,0]]):
            raise ValueError('CAD axes differ from spherical-wrist model')
        for ax,j in zip(arm.axes[3:],arm.pivots[3:]):
            if np.linalg.norm(np.cross(self.w-j,ax))>1e-8:raise ValueError('Non-concurrent wrist axes')
        if not np.allclose(arm.pivots[:3,1],0) or not np.isclose(arm.pivots[0,0],0):raise ValueError('Unexpected shoulder geometry')
        uv=arm.pivots[2,[0,2]]-arm.pivots[1,[0,2]]
        fv=self.w[[0,2]]-arm.pivots[2,[0,2]]
        self.shoulder=arm.pivots[1,[0,2]]
        self.u_len,self.f_len=np.linalg.norm(uv),np.linalg.norm(fv)
        self.u_ang,self.f_ang=np.arctan2(uv[1],uv[0]),np.arctan2(fv[1],fv[0])
        self.d=arm.mount[:3,:3]@(arm.physical_tip+.05*arm.spray_axis)+arm.mount[:3,3]-self.w
        self.a0=arm.mount[:3,:3]@arm.spray_axis;self.a0/=np.linalg.norm(self.a0)
    def alignment(self,axis):
        v=np.cross(self.a0,axis);dot=np.clip(self.a0@axis,-1,1);n=np.linalg.norm(v)
        if n<1e-12:
            if dot>0:return Rotation.identity()
            v=np.cross(self.a0,[0.,0.,1.])
            if np.linalg.norm(v)<1e-12:v=np.cross(self.a0,[0.,1.,0.])
            return Rotation.from_rotvec(v/np.linalg.norm(v)*np.pi)
        return Rotation.from_rotvec(np.arctan2(n,dot)*v/n)
    def roll_at(self,q,axis):
        native=self.arm.transforms(q)[-1][:3,:3];now=native@self.a0
        v=np.cross(now,axis);n=np.linalg.norm(v)
        if n>1e-10:
            native=Rotation.from_rotvec(np.arctan2(n,now@axis)*v/n).as_matrix()@native
        diff=Rotation.from_matrix(native@self.alignment(axis).as_matrix().T)
        return float(diff.as_rotvec()@axis)
    def first_three(self,point,axis,roll,tr):
        tr=np.asarray(tr);rot=Rotation.from_rotvec(roll*axis)*self.alignment(axis)
        wc=point-rot.apply(self.d)
        local=self.base.T@(wc-self.arm.base_zero[:3,3])
        xyz=np.tile(local,(len(tr),1))-np.outer(tr,self.base.T@np.array([self.arm.rail_sign,0.,0.]))
        r=np.hypot(xyz[:,0],xyz[:,1]);q1=np.arctan2(xyz[:,1],xyz[:,0])
        dx=r-self.shoulder[0];dz=xyz[:,2]-self.shoulder[1]
        co=(dx**2+dz**2-self.u_len**2-self.f_len**2)/(2*self.u_len*self.f_len)
        ok=(np.abs(co)<=1.00000000001)
        # The positive elbow branch has q3 <= (f_ang-u_ang), outside this CAD's lower joint limit.
        if self.arm.limits_rad[2,0] <= self.f_ang-self.u_ang:raise ValueError('Second elbow branch requires enumeration')
        diff=-np.arccos(np.clip(co,-1,1));q3=self.f_ang-self.u_ang-diff
        q2=self.u_ang-(np.arctan2(dz,dx)-np.arctan2(self.f_len*np.sin(diff),self.u_len+self.f_len*co))
        triples=np.column_stack([q1,wrap(q2),wrap(q3)])
        ok &= np.all((triples>=self.arm.limits_rad[:3,0])&(triples<=self.arm.limits_rad[:3,1]),axis=1)
        # Forward radial shoulder branch is the proposal family represented here.
        return tr[ok],triples[ok],rot.as_matrix()
    def solve(self,point,axis,roll,tr):
        rail,triple,orientation=self.first_three(point,axis,roll,tr)
        if not len(rail):return np.empty((0,7))
        yaw=Rotation.from_rotvec(np.outer(triple[:,0],[0.,0.,1.]))
        pitch=Rotation.from_rotvec(np.outer(triple[:,1]+triple[:,2],[0.,1.,0.]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            wrist=((yaw*pitch).inv()*Rotation.from_matrix(self.base.T@orientation)).as_euler('XYX')
        ret=[]
        for w in (wrist,np.column_stack([wrap(wrist[:,0]+np.pi),-wrist[:,1],wrap(wrist[:,2]+np.pi)])):
            good=np.all((w>=self.arm.limits_rad[3:,0])&(w<=self.arm.limits_rad[3:,1]),axis=1)
            if np.any(good):ret.append(np.column_stack([rail[good],triple[good],w[good]]))
        return np.vstack(ret) if ret else np.empty((0,7))

def nearest_equivalent(choices,previous,bounds):
    """Bounded equivalents on wrist axes prevent artificial wraps in a fixed-roll path."""
    adjusted=choices.copy()
    for k in (4,6):
        for i,row in enumerate(choices):
            options=[row[k]+shift for shift in (-2*np.pi,0,2*np.pi) if bounds[k,0]<=row[k]+shift<=bounds[k,1]]
            adjusted[i,k]=min(options,key=lambda v:abs(v-previous[k]))
    return adjusted[np.argmin(np.linalg.norm(adjusted-previous,axis=1))]
