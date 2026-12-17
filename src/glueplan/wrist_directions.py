"""Screen outlet directions before solving the rail and arm, in station coordinates."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc


def wrist_directions(arm, approach, up, *, min_rise_m=.04, power=16, seed=637):
    """Generate orientations raising the wrist toward the available opening.

    approach points from the bead towards the opening. Both directions use
    the same coordinates as the target. Each yielded offset is wrist minus TCP.
    """
    opening = np.asarray(approach, float)
    vertical = np.asarray(up, float)
    if (opening.shape!=(3,) or vertical.shape!=(3,) or not np.isfinite([opening,vertical]).all()
            or not np.linalg.norm(vertical) or not np.linalg.norm(opening)):
        raise ValueError('Two finite nonzero directions required')
    vertical = vertical / np.linalg.norm(vertical)
    tip = arm.physical_tip + arm.virtual_extension_m*arm.spray_axis
    wrist = np.linalg.solve(arm.mount, np.r_[arm.pivots[-1],1.])[:3]
    u,b,c = qmc.Sobol(3,scramble=True,seed=seed).random_base2(power).T
    b,c = b*2*np.pi,c*2*np.pi
    rot = Rotation.from_quat(np.column_stack((np.sqrt(1-u)*np.sin(b),np.sqrt(1-u)*np.cos(b),
                                             np.sqrt(u)*np.sin(c),np.sqrt(u)*np.cos(c)))).as_matrix()
    offsets = rot @ (wrist-tip)
    for index in np.flatnonzero((offsets @ vertical > min_rise_m) & (offsets @ opening > 0)):
        yield int(index), rot[index], offsets[index]


def clear_between(pts,tip,first,last,local_free,step=.008):
    """Probe unsampled intervals in order of length before an arm solve."""
    lengths=np.linalg.norm(np.diff(pts,axis=0),axis=1)
    arc=np.r_[0.,np.cumsum(lengths)]
    if not arc[-1]:
        return False
    delta=Rotation.from_matrix(last@first.T).as_rotvec()
    turning=np.linalg.norm(delta)>1e-12
    T=np.eye(4)
    for j in np.argsort(-lengths):
        n=int(np.ceil(lengths[j]/step))
        for k in range(1,n):
            f=k/n
            u=(arc[j]+lengths[j]*f)/arc[-1]
            R=Rotation.from_rotvec(u*delta).as_matrix()@first if turning else first
            T[:3,:3]=R
            T[:3,3]=pts[j]+f*(pts[j+1]-pts[j])-R@tip
            if not local_free(T):
                return False
    return True


def turn_strokes(arm, points, approach, up, local_free, gun_free, *, retained=3,
                 endpoint_budget=32, direction_budget=5000):
    """Interpolate the shortest wrist rotation by arc length, valve order unchanged."""
    pts=np.asarray(points,float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    if not arc[-1]:
        return
    arc/=arc[-1]
    tip=arm.physical_tip+arm.virtual_extension_m*arm.spray_axis
    def pose(p,R):
        T=np.eye(4)
        T[:3,:3]=R
        T[:3,3]=p-R@tip
        return T
    ends=[[],[]]
    for i,R,d in wrist_directions(arm,approach,up):
        for group,point in zip(ends,(pts[0],pts[-1])):
            if len(group)>=endpoint_budget:
                continue
            T=pose(point,R)
            if local_free(T) and gun_free(T):
                group.append((i,R,d))
        if min(map(len,ends))>=endpoint_budget or i>=direction_budget:
            break
    pairs=sorted((np.linalg.norm(A-B),i,j,A,B,d) for i,A,d in ends[0]
                 for j,B,_ in ends[1] if i!=j)
    for _,i,j,A,B,d in pairs:
        delta=Rotation.from_matrix(B@A.T).as_rotvec()
        rotations=Rotation.from_rotvec(arc[:,None]*delta).as_matrix()@A
        mid=[pose(p,R) for p,R in zip(pts[1:-1],rotations[1:-1])]
        if all(map(local_free,mid)) and clear_between(pts,tip,A,B,local_free) and all(map(gun_free,mid)):
            yield f'{i}-{j}',rotations,d
            retained-=1
            if retained<=0:
                return


def screen_stroke(arm, points, approach, up, local_free, gun_free, *, retained=10,
                  direction_budget=4096, **options):
    """Yield gun-only candidates. Both predicates receive a full tool transform.

    The local test only rejects. The full test must check the physical gun
    in each requested body position. A candidate needs separate full-arm,
    interpolation, entry/exit and fleet checks.
    """
    target = np.asarray(points, float)
    tip = arm.physical_tip + arm.virtual_extension_m*arm.spray_axis
    # An admissible start is not a stroke. Spend a bounded extra search
    # on paths whose later reference points reject most orientations.
    kept = starts = 0
    order = list(range(1,len(target)))
    local_order = list(reversed(range(len(target))))
    from itertools import islice
    for index, rotation, offset in islice(wrist_directions(arm, approach, up, **options),direction_budget):
        T = np.eye(4)
        T[:3,:3] = rotation
        delta=rotation@tip
        # A blocked downstream tip cannot be rescued by a clear start.
        # Spend the full-gun quota only after screening every source point.
        for j in local_order:
            T[:3,3]=target[j]-delta
            if not local_free(T):
                if j!=local_order[0]:
                    local_order.remove(j)
                    local_order.insert(0,j)
                break
        else:
            if not clear_between(target,tip,rotation,rotation,local_free):
                continue
            T[:3,3] = target[0]-delta
            if not gun_free(T):
                continue
            starts += 1
            for j in order:
                T[:3,3] = target[j]-delta
                if not gun_free(T):
                    if j != order[0]:
                        order.remove(j)
                        order.insert(0,j)
                    break
            else:
                kept += 1
                yield index, rotation, offset
            if kept >= retained or starts >= 5*retained:
                break
