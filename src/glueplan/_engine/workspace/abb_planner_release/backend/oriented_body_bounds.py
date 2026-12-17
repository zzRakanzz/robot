"""Conservative separation of an original part box and body bucket boxes."""
import numpy as np


def projected_box_lower_bounds(local_lo,local_hi,transform,bucket_lo,bucket_hi):
    """Projection gaps exclude distant pairs; they never accept contact states.

    The local vertex enclosure is transformed as a whole. Body bucket boxes
    enclose all their original triangle vertices, including long triangles.
    """
    local_lo=np.asarray(local_lo,float);local_hi=np.asarray(local_hi,float)
    transform=np.asarray(transform,float);lo=np.asarray(bucket_lo,float);hi=np.asarray(bucket_hi,float)
    if(local_lo.shape!=(3,)or local_hi.shape!=(3,)or transform.shape!=(4,4)
        or lo.ndim!=2 or lo.shape[1]!=3 or hi.shape!=lo.shape
        or np.any(local_lo>local_hi)or np.any(lo>hi)
        or not all(np.isfinite(x).all()for x in(local_lo,local_hi,transform,lo,hi))):
        raise ValueError('Finite local part bounds, affine transform and body boxes required')
    if not np.array_equal(transform[3],[0.,0.,0.,1.]):raise ValueError('Homogeneous transform required')
    rotation=transform[:3,:3];norm=np.linalg.norm(rotation,axis=0)
    if np.any(norm==0.):raise ValueError('Nondegenerate part directions required')
    # Shorten unit directions outwards so a projection gap remains a distance
    # lower bound despite the finite precision of the norm computation.
    directions=rotation/(norm*(1+8*np.finfo(float).eps))
    local_center=.5*(local_lo+local_hi);local_half=.5*(local_hi-local_lo)
    center=rotation@local_center+transform[:3,3]
    body_center=.5*(lo+hi);body_half=.5*(hi-lo)
    robot_radius=local_half@np.abs(rotation.T@directions)
    body_radius=body_half@np.abs(directions)
    gaps=np.abs((body_center-center)@directions)-body_radius-robot_radius
    # Include the transform operands as well as their result: large local
    # coordinates can cancel a large translation in the world-space centre.
    scale=(np.abs(body_center)+np.abs(rotation)@np.abs(local_center)+np.abs(transform[:3,3])
        +body_half+np.abs(rotation)@local_half).sum(1)+1.
    guard=64*np.finfo(float).eps*scale
    return np.maximum(0.,gaps.max(1)-guard)
