"""Alternate shoulder configuration with the wrist behind the local A1 axis."""
import numpy as np
from analytic_spray_ik import AnalyticArm,Rotation,wrap

class BackwardShoulder(AnalyticArm):
    def first_three(self,point,axis,roll,tr):
        tr=np.asarray(tr);rot=Rotation.from_rotvec(roll*axis)*self.alignment(axis)
        wc=point-rot.apply(self.d);local=self.base.T@(wc-self.arm.base_zero[:3,3])
        xyz=np.tile(local,(len(tr),1))-np.outer(tr,self.base.T@np.array([self.arm.rail_sign,0.,0.]))
        r=-np.hypot(xyz[:,0],xyz[:,1]);yaw=wrap(np.arctan2(xyz[:,1],xyz[:,0])+np.pi)
        dx=r-self.shoulder[0];dz=xyz[:,2]-self.shoulder[1]
        co=(dx**2+dz**2-self.u_len**2-self.f_len**2)/(2*self.u_len*self.f_len)
        ok=abs(co)<=1.00000000001
        diff=-np.arccos(np.clip(co,-1,1));q3=self.f_ang-self.u_ang-diff
        q2=self.u_ang-(np.arctan2(dz,dx)-np.arctan2(self.f_len*np.sin(diff),self.u_len+self.f_len*co))
        triples=np.column_stack([yaw,wrap(q2),wrap(q3)])
        ok&=np.all((triples>=self.arm.limits_rad[:3,0])&(triples<=self.arm.limits_rad[:3,1]),axis=1)
        return tr[ok],triples[ok],rot.as_matrix()
