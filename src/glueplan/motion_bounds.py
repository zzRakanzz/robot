"""Conservative part displacement bounds for a fixed workpiece."""
from dataclasses import replace
from itertools import product
import numpy as np


class MotionBounds:
    """Skip a part only when every point must remain beyond the query cap.

    The Euclidean norm of an affine displacement is convex. Its maximum
    over an enclosing box is bounded by the largest corner displacement.
    A wide query supplies a lower bound; the original narrow query resolves
    any potentially limiting part at the current pose.
    """
    def __init__(self, body, wide, guard):
        if not (0<body.cap<wide.cap and 0<=guard<wide.cap-body.cap):
            raise ValueError('Invalid clearance horizons')
        if body.geometry is not wide.geometry:
            raise ValueError('Bounds must refer to the same fixed workpiece')
        self.body=body
        self.wide=wide
        self.guard=guard
        self.anchors={}
        self.skipped=0

    def clearance(self, pose):
        near=[]
        for p in pose.parts:
            part=p.part
            T=p.transform
            prev=self.anchors.get(p.name)
            if prev is None or prev[0] is not part:
                corners=np.array(list(product(*zip(part.lo,part.hi))))
            else:
                _,corners,base,radius,certified=prev
                change=T[:3]-base
                delta=corners @ change[:,:3].T+change[:,3]
                d2=np.max(np.einsum('ij,ij->i',delta,delta))
                if d2<radius*radius:
                    if certified:
                        self.skipped+=1
                    else:
                        near.append(p)
                    continue
            gap,_,status=self.wide.clearance(replace(pose,parts=(p,)))
            slack=gap-self.body.cap-4*self.guard
            certified=status=='separated' and np.isfinite(gap) and slack>0
            if not certified:
                near.append(p)
                # While close, go directly to the original query.
            radius=slack if certified else self.wide.cap-self.body.cap
            self.anchors[p.name]=(part,corners,T[:3].copy(),radius,certified)
        if not near:return self.body.cap,None,'separated'
        return self.body.clearance(replace(pose,parts=tuple(near)))
