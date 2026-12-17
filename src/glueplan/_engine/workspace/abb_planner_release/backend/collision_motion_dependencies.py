"""Find joints that change a reported self-collision pair's relative placement."""
import numpy as np
def relative_motion_axes(q7,pair,transforms_at,limits,*,finite_step=1e-4,sensitivity_tolerance=1e-6):
    q=np.asarray(q7,float);limits=np.asarray(limits,float);states=transforms_at(q)
    if any(name not in states for name in pair):raise ValueError('Reported self-pair absent from actual source transforms')
    def relative(values):
        poses=transforms_at(values);A,B=poses[pair[0]],poses[pair[1]]
        return np.linalg.inv(A)@B
    baseline=relative(q);rows=[]
    for axis in range(7):
        derivatives=[]
        for sign in(-1,1):
            value=q.copy();value[axis]=np.clip(q[axis]+sign*finite_step,*limits[axis]);delta=value[axis]-q[axis]
            if abs(delta)<1e-12:continue
            pose=relative(value);translation=np.linalg.norm(pose[:3,3]-baseline[:3,3])/abs(delta)
            rotation=np.linalg.norm(pose[:3,:3]-baseline[:3,:3])/abs(delta)
            derivatives.append(float(max(translation,.1*rotation)))
        score=max(derivatives,default=0.)
        rows.append(dict(axis_index=axis,axis_name='E1'if axis==0 else f'J{axis}',relative_pose_sensitivity=score,active=score>sensitivity_tolerance))
    return dict(active_axis_indices=[row['axis_index']for row in rows if row['active']],axes=rows,
        interpretation='local kinematic influence, not a proof that any proposed offset is collision-free',geometry_queries=0)
