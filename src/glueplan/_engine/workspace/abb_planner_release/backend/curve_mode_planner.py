"""New-reference native-IK proposals and ordered process/complete-cycle checks.

Network actions are proposals. Full single-robot acceptance requires verified
closed-gun approach, the entire ordered process, and closed-gun exit. Common-
time verification against all moving peers remains a separate station stage.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass,field,replace
from pathlib import Path
from time import perf_counter
import hashlib
import json
import math
import sys
import weakref

import numpy as np
from scipy.integrate import quad
from scipy.spatial.transform import Rotation,Slerp

from reference_curves import ReferenceCurve, fingerprint
from nonlinear_contact_step import nonlinear_contact_step
from process_accuracy import process_tracking,SOURCE_POSITION_TOLERANCE_M


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'publication_workbench/20261120/closed_loop_planning/code'))
from mode_generation import SourceModeGenerator
from verifier import AdaptiveEdgeVerifier,StateObservation,Thresholds,VerificationContext,signature
from experience_graph import ExperienceGraph


def _read(path):return json.loads(Path(path).read_text('utf-8-sig'))
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _state(q):
    q=np.asarray(q,float)
    if q.shape!=(7,) or not np.isfinite(q).all():raise ValueError('A finite q7 is required')
    return q


def _bind_observed_contact(state, work):
    """A failed observation and its trust radius resume the same repair budget."""
    from copy import deepcopy
    if work['context'] != state['context']:
        state.update(contact_stage_not_started=True,
                     previous_contact_context=dict(context=work['context'],source=state['warm_seed_source']))
        return
    scale=work['retained_trust_scale']
    if not math.isfinite(scale) or scale<0 or (scale==0 and work.get('terminal_status') is None):
        raise ValueError('Invalid retained contact trust scale')
    state.update(contact_trust_scale=scale,contact_revision_work=deepcopy(work))


def _point_and_jacobian(arm,q):
    """Use the current model's virtual point and spray-axis derivatives."""
    return arm.point_and_jacobian(q)


def terminal_follow(arm,order,traversal,points,states,bounds,continuity,check,available):
    """Transport a partial solution, then screen the missing endpoint first.

    A smooth offset in the TCP position null space vanishes at the retained
    anchor. A successful proposal still requires the ordinary edge checks.
    """
    if not 3<=traversal<len(order) or check is None:return
    if abs(order[-1]-order[0])!=len(order)-1:return
    path=np.asarray(points)[order]
    arc=np.r_[0.,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
    last=traversal-1
    if arc[last]<.35*arc[-1] or arc[-1]<=arc[last]:return
    start=max(0,int(np.searchsorted(arc,arc[last]-.085,side='right'))-1)
    low,high=bounds.T
    def project(x,target):
        for _ in range(15):
            p,_,J,_=arm.point_and_jacobian(x)
            err=target-p
            if np.linalg.norm(err)<.00008:return x
            x=np.clip(x+np.clip(np.linalg.lstsq(J,err,rcond=1.e-6)[0],-.08,.08),low,high)
    nominal=[states[i].copy() for i in order[start:traversal]]
    for target in path[traversal:]:
        if available and not available():return
        q=project(nominal[-1],target)
        if q is None:return
        nominal.append(q)
    J=arm.point_and_jacobian(states[order[last]])[2]
    axes=np.linalg.svd(J,full_matrices=True)[2][3:]
    delta=np.r_[.1,np.full(len(low)-1,continuity)]
    weights=((arc[start:]-arc[start])/(arc[-1]-arc[start]))**2
    weights*=3.-2.*np.sqrt(weights)
    for shift in [np.zeros_like(low)]+[s*n for s in (.05,-.05,.12,-.12,.24,-.24)for n in axes]:
        nodes=[];ids=[]
        for j in range(len(nominal)-1,0,-1):
            if available and not available():return
            q=project(nominal[j]+shift*weights[j],path[start+j])
            if q is None or not np.isfinite(q).all() or np.any(q<low) or np.any(q>high):break
            if nodes and np.any(abs(nodes[-1]-q)>delta):break
            if j==1 and np.any(abs(nominal[0]-q)>delta):break
            row=check(q)
            if not row['valid']:break
            nodes.append(q);ids.append(row.get('observation_id'))
        else:
            return dict(anchor=start,onset=last,stop=len(order),nodes=nodes[::-1],ids=ids[::-1],
                        link=None,method='terminal_nullspace',offset=shift.tolist())


def relieved_follow(arm,order,traversal,entry,points,states,observations,bounds,continuity,
                    validity_callback,budget_available):
    """Rewind before sustained link proximity and favour motion beyond that link."""
    if traversal<3 or traversal>=len(order) or len(observations)!=traversal:return
    # The fixed entry separates two independent directions of a process curve.
    begin=0 if traversal<=entry else entry+1
    stop=entry+1 if begin==0 else len(order)
    if traversal-begin<3:return
    def limiting_link(row):
        gaps=[x for x in row.get('body_scenarios',()) if x.get('pair')]
        if not gaps:return
        gap=min(gaps,key=lambda x:x.get('clearance_m',float('inf')))
        name=gap['pair'][0]
        if gap['clearance_m']<=.0012 and name.startswith('LINK') and name[4:].isdigit():
            return int(name[4:])
    link=limiting_link(observations[-1])
    if link is None or not 1<=link<=6:return
    onset=traversal-1
    while onset>begin and limiting_link(observations[onset-1])==link:onset-=1
    if traversal-onset<2 or onset==begin:return
    # Start one spray extension upstream where there is still room to turn.
    anchor=onset;distance=0.
    while anchor>begin and distance<arm.virtual_extension_m:
        distance+=np.linalg.norm(points[order[anchor]]-points[order[anchor-1]])
        anchor-=1
    if anchor==onset:return
    q=states[order[anchor]].copy()
    mobility=np.ones(7);mobility[0]=.35
    mobility[:link]*=.08
    weights=mobility**2
    updates=[];ids=[]
    delta=np.r_[.10,np.full(6,continuity)]
    for index in order[anchor+1:stop]:
        if budget_available is not None and not budget_available():return
        low=np.maximum(bounds[:,0],q-delta);high=np.minimum(bounds[:,1],q+delta)
        for _ in range(7):
            point,_,jac,_=arm.point_and_jacobian(q)
            error=points[index]-point
            if np.linalg.norm(error)<1e-5:break
            step=(weights[:,None]*jac.T)@np.linalg.solve((jac*weights)@jac.T+np.eye(3)*1e-10,error)
            q=np.clip(q+step,low,high)
        if (not np.isfinite(q).all() or
                not np.linalg.norm(arm.process_point(q)[0]-points[index])<=.0005):return
        receipt=validity_callback(q)
        if not receipt['valid']:return
        updates.append(q.copy());ids.append(receipt.get('observation_id'))
    return dict(anchor=anchor,onset=onset,stop=stop,link=link,nodes=updates,ids=ids)


def entry_contact_direction(repair, accepted_q):
    """Keep a separating direction after point recovery, not an old distance verdict."""
    if not repair or repair.get('status') != 'point_geometry_passed':
        return None
    for step in reversed(repair.get('iterations', [])):
        feedback = step.get('feedback') or {}
        constraints = feedback.get('linear_constraints', [])
        if not constraints:
            continue
        active = min(constraints, key=lambda c: c['gap_m'] - c['required_m'])
        if active['gap_m'] >= active['required_m']:
            continue
        return dict(gradient=active['gradient'], pair=active['pair'],
                    reference_q7=accepted_q.tolist(), radius=feedback['radius_q7'])
    return None


def tangent_entry_seed(arm, previous, point, lo, hi, direction, speeds):
    """Local redundancy motion at a closed-gun step, followed by a fresh CAD query."""
    if not direction:
        return None
    g = np.asarray(direction['gradient'], float)
    radius = np.asarray(direction['radius'], float)
    # The normal is local to the moving contact bodies. Distal wrist motion
    # does not invalidate a shoulder/door gradient with zero wrist components.
    active = np.abs(g) > 1.e-8
    if not active.any() or np.any(np.abs(previous - direction['reference_q7'])[active] > radius[active]):
        return None
    q = previous.copy()
    for _ in range(3):
        p, _, jac, _ = _point_and_jacobian(arm, q)
        error = point - p
        if np.linalg.norm(error) < 1.e-5:
            return q
        J = jac * speeds
        inv = np.linalg.pinv(J, rcond=1.e-6)
        dq = inv @ error
        n = g * speeds
        tangent = n - inv @ (J @ n)
        # Recover a small clearance reserve while following the TCP. Fall
        # back to the ordinary point solver near a limit or singularity.
        desired = min(0.00025, 0.05 * np.linalg.norm(error))
        gap = desired - g @ (q - previous) - n @ dq
        if gap > 0.:
            scale = tangent @ tangent
            if scale < 1.e-12:
                return None
            dq += tangent * (gap / scale)
        q = q + speeds * dq
        if not np.isfinite(q).all() or np.any(q < lo) or np.any(q > hi) or np.any(np.abs(q-previous) > radius):
            return None
    return q if np.linalg.norm(arm.process_point(q)[0]-point) < 1.e-5 else None



@dataclass(frozen=True)
class ProposedCurveRoute:
    status:str
    task_id:str
    robot_id:str
    tool_id:str
    reference_revision:str
    candidate_id:str
    q:tuple[tuple[float,...],...]=()
    source_u:tuple[float,...]=()
    t_s:tuple[float,...]=()
    targets_m:tuple[tuple[float,...],...]=()
    metadata:dict=field(default_factory=dict)
    failure:dict|None=None

    @property
    def accepted(self):return False

    @property
    def duration_s(self):return self.t_s[-1] if self.t_s else None

    def to_dict(self):return asdict(self)

    def assert_identity(self):
        payload=self.to_dict();expected=payload.pop('candidate_id')
        if expected!=fingerprint(payload):
            raise ValueError('Proposal changed without a new candidate ID')


@dataclass(frozen=True)
class VerificationBudget:
    max_queries:int=5000
    time_limit_s:float=60.
    max_depth:int=18
    maximum_period_s:float=.025
    maximum_joint_step_rad:float=.01
    maximum_rail_step_m:float=.004

    def __post_init__(self):
        if (type(self.max_queries) is not int or self.max_queries<1
                or type(self.max_depth) is not int or self.max_depth<0
                or any(not math.isfinite(x) or x<=0 for x in (self.time_limit_s,
                    self.maximum_period_s,self.maximum_joint_step_rad,self.maximum_rail_step_m))):
            raise ValueError('Positive finite verification budgets are required')


class _BudgetStop(Exception):pass


class _BudgetState:
    def __init__(self,budget):
        self.budget=budget;self.started=perf_counter();self.queries=0

    def before_query(self):
        if self.queries>=self.budget.max_queries or perf_counter()-self.started>=self.budget.time_limit_s:
            raise _BudgetStop('query_or_wall_budget_exhausted')
        self.queries+=1

    @property
    def elapsed(self):return perf_counter()-self.started


def _budget(value):
    if value is None:return VerificationBudget()
    if isinstance(value,VerificationBudget):return value
    if isinstance(value,dict):return VerificationBudget(**value)
    raise TypeError('Budget must be VerificationBudget or its keyword dictionary')


def _route(payload):
    temporary=ProposedCurveRoute(**dict(payload,candidate_id=''))
    unsigned=temporary.to_dict();unsigned.pop('candidate_id')
    return replace(temporary,candidate_id=fingerprint(unsigned))


def transverse_entry_seeds(arm,target,lo,hi,available,feedback=None):
    """Aim a nearly level forearm through the lateral span before bending the wrist."""
    from scipy.optimize import least_squares
    if (len(lo)!=7 or getattr(arm,'joint_count',0)!=6 or not getattr(arm,'rail_sign',0)
            or np.any(hi<=lo)):return
    base=arm.base_zero
    lateral=target[1]-base[1,3]
    span=np.linalg.norm(arm.pivots[4]-arm.pivots[2])
    if span<=0 or abs(lateral)<span:return
    aim=base[:3,:3].T@np.array([0.,np.sign(lateral),0.])
    yaw=math.atan2(aim[1],aim[0])
    rail=(target[0]-base[0,3])/arm.rail_sign
    rest_height=arm.pivots[4,2]-arm.pivots[2,2]
    tried=set()
    queue=[(rail+f*span,True,1.) for f in (.375,-.375,.25,-.25,.5,-.5)]
    while queue:
        if not available():return
        station,coarse,height_factor=queue.pop(0)
        rail0=float(np.clip(station,lo[0],hi[0]))
        if (rail0,height_factor) in tried:continue
        tried.add((rail0,height_factor))
        v=np.clip(np.array([rail0,yaw,0.,0.,0.,math.pi/8.,0.]),lo,hi)
        def residual(q):
            tcp,direction,tip=arm.process_point(q)
            chain=arm.transforms(q)
            elbow,roll,wrist=[chain[i][:3,:3]@arm.pivots[i]+chain[i][:3,3] for i in (2,3,4)]
            axis=wrist-roll
            drop=elbow[2]-wrist[2]+rest_height-height_factor*np.linalg.norm(tcp-tip)
            return np.r_[tcp-target,.05*drop,.01*(q[0]-v[0]),.001*(q-v),
                         .02*(direction[0]-.5*axis[0]/max(np.linalg.norm(axis),1.e-9))]
        q=least_squares(residual,v,bounds=(lo,hi),max_nfev=75).x
        if np.linalg.norm(arm.process_point(q)[0]-target)>.0005:continue
        yield q
        if not coarse or feedback is None:continue
        obs=feedback()
        if (not obs['valid'] and obs['self_clearance_m']<obs['minimum_body_m']
                and obs['minimum_body_m']>0):
            # Re-solve at neighboring rail stations before abandoning a clear opening.
            step=math.copysign(span/128,rail0-rail)
            # Moving the slide alone can trade linkage clearance for pillar
            # contact. Also change the elbow-to-wrist drop at the original
            # station. The TCP target and physical tip offset stay fixed.
            queue[:0]=[(rail0+step,False,1.),(rail0-step,False,1.),
                       (rail0,False,2.),(rail0,False,1.5)]


def release_shoulder_elbow(previous, stalled, lo, hi):
    """Restart a bound-locked first-point solve inside the two joint ranges."""
    block=slice(2,4)
    span=hi[block]-lo[block]
    margin=np.minimum(stalled[block]-lo[block],hi[block]-stalled[block])
    if not np.all(margin<=1e-5*span):return None
    q=previous.copy()
    q[block]=(lo[block]+hi[block])*.5
    return q if np.linalg.norm(q-previous)>1e-8 else None


def target_facing_seed(arm, target, previous, lo, hi):
    """Align the first revolute axis with the target after a stalled parked-pose IK."""
    base = arm.transforms(previous)[0]
    pivot = base[:3,:3] @ arm.pivots[0] + base[:3,3]
    axis = base[:3,:3] @ arm.axes[0]
    axis = axis / np.linalg.norm(axis)
    a = arm.process_point(previous)[0] - pivot
    b = np.asarray(target) - pivot
    a -= axis * (axis @ a)
    b -= axis * (axis @ b)
    if min(np.linalg.norm(a),np.linalg.norm(b)) < 1e-9:
        return None
    yaw = math.atan2(axis @ np.cross(a,b), a @ b)
    if abs(yaw) < 1e-8:
        return None
    q = np.asarray(previous,float).copy()
    # A restricted joint may not be able to take the shortest turn.
    q[1] = min((np.clip(previous[1]+yaw+k*2*math.pi,lo[1],hi[1]) for k in (0,-1,1)),
               key=lambda v:(round(1-math.cos(v-previous[1]-yaw),12),abs(v-previous[1])))
    return q if abs(q[1]-previous[1]) > 1e-8 else None


def _tcp_axis_radii(arm):
    """Serial-chain displacement radii for a conservative TCP speed bound."""
    required=('pivots','mount','physical_tip','spray_axis')
    if not all(hasattr(arm,name) for name in required):return None
    pivots=np.asarray(arm.pivots,float)
    if pivots.shape!=(arm.joint_count,3):return None
    terminal=arm.mount[:3,:3]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)+arm.mount[:3,3]
    final_radius=float(np.linalg.norm(terminal-pivots[-1]))
    links=np.linalg.norm(np.diff(pivots,axis=0),axis=1)
    return np.array([float(links[j:].sum())+final_radius for j in range(arm.joint_count)])


def _reference_samples(curve,spacing,extra_u=(),*,protected_u=None):
    """Keep curve knots and source corners in addition to <=5mm arc samples.

    A uniform 5mm sequence can straddle a short rounded corner. Its straight
    joint interpolation then misses the ordered curve even when every IK node
    is exact. These structural nodes are part of the proposal, not a relaxed
    tracking test. Arc positions of added nodes use the actual signed cubic.
    """
    count=max(2,int(math.ceil(curve.length_m/(spacing*(1.-1e-6))))+1)
    initial=curve.sample_arclength(count)
    spans=curve.to_dict()['bezier_spans']
    structural=np.r_[initial['u'],curve.source_progress,
        [value for span in spans for value in (span['u0'],span['u1'])]]
    rejected=[]
    if protected_u is None:
        u=np.unique(np.r_[structural,extra_u])
    else:
        # Only optional restoration targets obey the existing source-refinement resolution.
        u=np.unique(np.r_[structural,protected_u])
        source_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(curve.source_points_m,axis=0),axis=1))]
        for value in np.unique(np.asarray(extra_u,float)):
            index=int(np.searchsorted(u,value))
            if index<len(u)and u[index]==value:continue
            if (index==0 or index==len(u)or
                    np.min(np.diff(np.interp([u[index-1],value,u[index]],curve.source_progress,source_arc)))<.0005):
                rejected.append(float(value));continue
            u=np.insert(u,index,value)
    resolution=dict(optional_source_resolution_m=.0005 if protected_u is not None else None,
        rejected_optional_source_u=rejected)
    if not spans:
        return dict(points_m=curve.eval(u),u=u,arc_length_m=np.zeros(len(u)),arc_progress=u,**resolution)
    accumulated=[0.];pieces=[]
    for span in spans:
        control=np.asarray(span['control_points_m'],float)
        derivative=3.*np.diff(control,axis=0)
        def speed(t,derivative=derivative):
            value=(1.-t)**2*derivative[0]+2.*t*(1.-t)*derivative[1]+t*t*derivative[2]
            return float(np.linalg.norm(value))
        length=quad(speed,0.,1.,epsabs=1e-12,epsrel=1e-11)[0]
        pieces.append((span['u0'],span['u1'],speed))
        accumulated.append(accumulated[-1]+length)
    endpoints=np.array([span[1] for span in pieces]);distances=[]
    for value in u:
        index=min(int(np.searchsorted(endpoints,value,side='right')),len(pieces)-1)
        first,last,speed=pieces[index]
        fraction=min(1.,max(0.,float((value-first)/(last-first))))
        distances.append(accumulated[index]+quad(speed,0.,fraction,epsabs=1e-12,epsrel=1e-11)[0])
    distances=np.asarray(distances);distances[0]=0.;distances[-1]=curve.length_m
    return dict(points_m=curve.eval(u),u=u,arc_length_m=distances,
                arc_progress=distances/curve.length_m if curve.length_m else u,**resolution)


def _contact_projection(A,rhs,Aeq,point_error,lower,upper,*,allow_elastic,budget_available,phase_I=None):
    """One shared normalized LP/QP; elasticity is only for invalid-state repair."""
    from copy import deepcopy
    from scipy.optimize import minimize,linprog,Bounds,LinearConstraint
    detail={}
    if phase_I is None:
        feasible=linprog(np.zeros(7),A_ub=-A,b_ub=-rhs,A_eq=Aeq,b_eq=point_error,
            bounds=np.column_stack((lower,upper)),method='highs',
            options=dict(primal_feasibility_tolerance=1e-9))
        phase=dict(status=int(feasible.status),success=bool(feasible.success),message=str(feasible.message),
            normalized_solution_z=None if feasible.x is None else feasible.x.tolist(),
            scope='current_point_linearization_and_original_trust_box')
    else:
        if allow_elastic:raise ValueError('Saved hard Phase I is only for the ordinary predecessor action')
        phase=deepcopy(phase_I);detail['phase_I_reused']=True
    detail['phase_I']=phase
    slack=0.;phase_solution=(None if phase['normalized_solution_z']is None else np.asarray(phase['normalized_solution_z'],float));phase_result=phase
    if not phase['success']:
        if phase['status']!=2:return 'contact_point_feasibility_unsolved',detail,None
        if not allow_elastic:return 'contact_point_linearization_infeasible',detail,None
        if budget_available is not None and not budget_available():return 'search_budget_pending',detail,None
        elastic=linprog(np.r_[np.zeros(7),1.],
            A_ub=-np.column_stack((A,np.ones(len(rhs)))),b_ub=-rhs,
            A_eq=np.column_stack((Aeq,np.zeros(3))),b_eq=point_error,
            bounds=[*zip(lower,upper),(0.,None)],method='highs',
            options=dict(primal_feasibility_tolerance=1e-9))
        phase_result=dict(status=int(elastic.status),success=bool(elastic.success),
            message=str(elastic.message),normalized_solution_z=None if elastic.x is None else elastic.x[:7].tolist(),
            minimum_contact_slack_m=None if elastic.x is None else max(0.,float(elastic.x[7])),
            scope='minimum_maximum_contact_violation_inside_original_point_and_step_bounds')
        detail['elastic_phase_I']=phase_result
        if not elastic.success:
            return ('contact_point_linearization_infeasible'if elastic.status==2 else
                'contact_point_feasibility_unsolved'),detail,None
        phase_solution=elastic.x[:7];slack=max(0.,float(elastic.x[7]))
    phase_margin=float(np.min(A@phase_solution+slack-rhs))
    phase_error=float(np.linalg.norm(Aeq@phase_solution-point_error))
    phase_box_error=float(max(0.,np.max(lower-phase_solution),np.max(phase_solution-upper)))
    phase_result.update(predicted_constraint_margin_m=phase_margin,linear_point_error_m=phase_error,
        normalized_box_violation=phase_box_error)
    detail['minimum_contact_slack_m']=slack
    if phase_margin < -1e-7 or phase_error>1e-7 or phase_box_error>1e-12:
        return 'contact_point_feasibility_unsolved',detail,None
    if budget_available is not None and not budget_available():return 'search_budget_pending',detail,None
    projected=minimize(lambda z:.5*float(z@z),phase_solution,jac=lambda z:z,
        method='SLSQP',bounds=Bounds(lower,upper),constraints=[
            LinearConstraint(A,rhs-slack,np.full(len(rhs),np.inf)),
            LinearConstraint(Aeq,point_error,point_error)],
        options=dict(maxiter=80,ftol=1e-12,disp=False))
    margin=float(np.min(A@projected.x-rhs))
    equality_error=float(np.linalg.norm(Aeq@projected.x-point_error))
    detail.update(solver_success=bool(projected.success),solver_status=int(projected.status),
        solver_message=str(projected.message),normalized_solution_z=projected.x.tolist(),
        predicted_constraint_margin_m=margin,elastic_constraint_margin_m=margin+slack,
        linear_point_error_m=equality_error)
    if not projected.success or margin+slack < -1e-7 or equality_error>1e-7:
        return 'contact_point_projection_unsolved',detail,None
    return 'ready',detail,projected.x

def _solve_predecessor_hard_step(arm,action,context,parent,*,robot_id,tool_id,validity_callback,
        contact_constraints_callback,budget_available,provenance,observed_reference,node_observations):
    """One shared hard point step; its candidate never inherits parent validity."""
    target=np.asarray(context['target_m'],float)
    if budget_available is not None and not budget_available():return 'pending',None
    def done(reason):
        action.update(phase='done',status=reason,completion_source=provenance)
        return 'failed',None
    current=validity_callback(parent);node_observations.append(current['observation_id'])
    if(current['q7']!=parent.tolist()or current['robot_id']!=robot_id or current['tool_symbol']!=tool_id
            or current['physical_scene']!=context['physical_scene']):
        raise ValueError('Predecessor QP requires the exact current physical parent observation')
    action.setdefault('original_parent_observation',observed_reference(current))
    action['current_parent_observation']=observed_reference(current)
    if current['valid']is not True:return done('predecessor_not_currently_valid')
    lower_q=np.asarray(context['lower_q7'],float);upper_q=np.asarray(context['upper_q7'],float)
    projected_now=False
    if action['phase']=='feedback':
        if contact_constraints_callback is None:return done('actual_contact_callback_unavailable')
        if budget_available is not None and not budget_available():return 'pending',None
        feedback=contact_constraints_callback(current,np.column_stack((lower_q,upper_q)))
        action['last_feedback_status']=feedback['status']
        if feedback['status']in('search_budget_pending','contact_diagnostic_budget_pending'):return 'pending',None
        if feedback['status']!='ready':return done(feedback['status'])
        action['last_feedback_merit_complete']=feedback['actual_limiting_pair_merit_complete']
        if not feedback['actual_limiting_pair_merit_complete']:return 'pending',None
        radius=np.asarray(feedback['radius_q7'],float)
        point,_,linear,_=_point_and_jacobian(arm,parent)
        step_lo=np.maximum(lower_q,parent-radius);step_hi=np.minimum(upper_q,parent+radius)
        action.update(phase='solve',feedback=feedback,feedback_source=provenance,
            linear_system=dict(linearization_q7=parent.tolist(),A_eq=(linear*radius[None,:]).tolist(),
                b_eq=(target-point).tolist(),normalized_step_lower=((step_lo-parent)/radius).tolist(),
                normalized_step_upper=((step_hi-parent)/radius).tolist(),step_lower_q7=step_lo.tolist(),
                step_upper_q7=step_hi.tolist()))
    if action['phase']=='solve':
        if budget_available is not None and not budget_available():return 'pending',None
        system=action['linear_system'];feedback=action['feedback']
        status,detail,z=_contact_projection(np.asarray(feedback['A'],float),np.asarray(feedback['rhs'],float),
            np.asarray(system['A_eq'],float),np.asarray(system['b_eq'],float),
            np.asarray(system['normalized_step_lower'],float),np.asarray(system['normalized_step_upper'],float),
            allow_elastic=False,budget_available=budget_available,phase_I=action['phase_I'])
        if action['phase_I']is None and 'phase_I'in detail:action['phase_I_source']=provenance
        if 'phase_I'in detail:action['phase_I']=detail['phase_I']
        action['solver']=detail
        if status=='search_budget_pending':return 'pending',None
        if status!='ready':return done(status)
        radius=np.asarray(feedback['radius_q7'],float)
        q=np.clip(parent+radius*z,np.asarray(system['step_lower_q7'])+1e-10,np.asarray(system['step_upper_q7'])-1e-10)
        error=float(np.linalg.norm(arm.process_point(q)[0]-target))
        action.update(phase='whole_state_check',q7=q.tolist(),position_error_m=error,qp_source=provenance)
        if error>.0005:return done('nonlinear_point_tolerance_not_met')
        projected_now=True
    q=np.asarray(action['q7'],float)
    error=action['position_error_m']if projected_now else float(np.linalg.norm(arm.process_point(q)[0]-target))
    if np.any(q<lower_q)or np.any(q>upper_q)or error>.0005:
        raise ValueError('Pending predecessor QP candidate differs from its original target/domain')
    if budget_available is not None and not budget_available():return 'pending',None
    checked=validity_callback(q);node_observations.append(checked['observation_id'])
    action.update(phase='done',observation=observed_reference(checked),completion_source=provenance,
        whole_state_accepted=bool(checked['valid']),status='point_geometry_passed'if checked['valid']else'point_geometry_rejected')
    if not checked['valid']:return 'failed',None
    return 'passed',dict(reason=None,q=q,position_error_m=error,evaluations=0,
        observation=checked,node_observations=[],local_redundancy_repairs=[],
        contact_guided_repair=None,point_search_state=None)


class CurveModePlanner:
    def __init__(self,workspace,reference_dataset,seed=20261121,*,
                 beam_width=4,maximum_spacing_m=.005,maximum_joint_node_step_rad=.35,
                 heldout_task_ids=None,generator=None):
        self.workspace=Path(workspace).resolve()
        self.reference_path=(Path(reference_dataset).resolve() if isinstance(reference_dataset,(str,Path)) else None)
        data=_read(self.reference_path) if self.reference_path else reference_dataset
        self.curves={task:ReferenceCurve.from_dict(value) for task,value in data['curves'].items()}
        self.generator=generator or SourceModeGenerator(workspace=self.workspace,seed=seed,beam_width=beam_width)
        if data['source_sha256']!=self.generator.bindings['source_sha256']:
            raise ValueError('Curve references and native IK use different source stations')
        if (not math.isfinite(maximum_spacing_m) or not 0<maximum_spacing_m<=.005
                or type(beam_width) is not int or beam_width<1
                or not math.isfinite(maximum_joint_node_step_rad) or maximum_joint_node_step_rad<=0):
            raise ValueError('Finite beam, at most 5mm spacing and positive continuity limits are required')
        self.seed=int(seed);self.beam_width=beam_width;self.spacing=maximum_spacing_m
        self.continuity=maximum_joint_node_step_rad
        if heldout_task_ids is None:
            path=self.reference_path.parent/'tasks_split.json' if self.reference_path else None
            heldout_task_ids=_read(path)['test'] if path and path.is_file() else ()
        self.heldout=set(heldout_task_ids)
        self._target_exclusive={}
        self.velocity_limits=np.deg2rad([150.,150.,150.,370.,330.,381.])
        self.rail_speed=.35;self.air_speed=1.;self.process_speed=.6
        config_path=self.workspace/'realistic_station_20261104/station_config.json'
        if config_path.is_file():
            config=_read(config_path)
            self.velocity_limits=np.deg2rad(config['planning_joint_speed_limits_deg_s'])
            self.rail_speed=float(config['planning_rail_speed_limit_m_s'])
            self.air_speed=float(config['air_tcp_speed_limit_m_s'])
            self.process_speed=float(config['dispense_tcp_speed_limit_m_s'])

    def _exclusive_target_seeds(self,task):
        if task not in self._target_exclusive:
            target=set();other=set()
            for row in self.generator.commands.get('assignments',[]):
                route=self.generator.commands['routes'][row['candidate_id']]
                states={tuple(map(float,q)) for motion in route['phases'].values() for q in motion['q']}
                (target if row['seam_id']==task or route.get('segment_id')==task else other).update(states)
            self._target_exclusive[task]=target-other
        return self._target_exclusive[task]

    def generate(self,task_id,robot_id,tool_id,seed_q,rail_controls,orientation_rotvec,*,orientation_profile=None,solution_rank=0,reverse_search=False,seed_progress=None):
        if task_id not in self.curves:raise ValueError('Unknown source task')
        curve=self.curves[task_id];seed_q=_state(seed_q)
        if task_id in self.heldout and tuple(seed_q) in self._exclusive_target_seeds(task_id):
            raise ValueError('A held-out task cannot use its own exclusive final historical q as initializer')
        arm=self.generator.arm(robot_id,tool_id)
        bounds=np.vstack((self.generator.config['rail_bounds_m'][robot_id],arm.limits_rad))
        rails=np.asarray(rail_controls,float);offset=np.asarray(orientation_rotvec,float)
        if (rails.shape!=(4,) or not np.isfinite(rails).all()
                or np.any(rails<bounds[0,0]) or np.any(rails>bounds[0,1])):
            raise ValueError('Four absolute E1 controls must lie in the fixed configured interval')
        if offset.shape!=(3,) or not np.isfinite(offset).all():
            raise ValueError('Orientation action must be a finite world rotation vector in radians')
        if np.any(seed_q<bounds[:,0]-1e-10) or np.any(seed_q>bounds[:,1]+1e-10):
            raise ValueError('Initializer violates the selected robot limits')
        sample=_reference_samples(curve,self.spacing,() if seed_progress is None else (float(seed_progress),));points=sample['points_m'];u=sample['u']
        s=sample['arc_progress']
        basis=np.stack(((1.-s)**3,3.*s*(1.-s)**2,3.*s*s*(1.-s),s**3),axis=1)
        rail_profile=basis@rails
        rotation=Rotation.from_rotvec(offset).as_matrix()@arm.tool(seed_q)[:3,:3]
        rotations=None
        if orientation_profile is not None:
            profile_u=np.asarray(orientation_profile['source_u'],float)
            profile_R=np.asarray(orientation_profile['rotations_world'],float)
            if (profile_u.ndim!=1 or len(profile_u)<2 or profile_R.shape!=(len(profile_u),3,3)
                    or not np.isfinite(profile_u).all() or not np.isfinite(profile_R).all()
                    or np.any(np.diff(profile_u)<=0.) or profile_u[0]>0. or profile_u[-1]<1.):
                raise ValueError('Orientation field must cover source_u [0,1] with ordered rotation samples')
            rotations=Slerp(profile_u,Rotation.from_matrix(profile_R))(u).as_matrix()
            rotation=rotations[0]
        if reverse_search:
            points=points[::-1];u=u[::-1];rail_profile=rail_profile[::-1]
            if rotations is not None:rotations=rotations[::-1];rotation=rotations[0]
        order=list(range(len(points)));interior_seed_index=None
        if seed_progress is not None and 0.<float(seed_progress)<1.:
            if reverse_search:raise ValueError('Interior seed and endpoint reversal are mutually exclusive')
            interior_seed_index=int(np.argmin(np.abs(u-float(seed_progress))))
            order=list(range(interior_seed_index,-1,-1))+list(range(interior_seed_index+1,len(points)))
            if rotations is not None:rotation=rotations[interior_seed_index]
        axis=rotation@arm.spray_axis
        models=(self.generator.forward(arm),self.generator.backward(arm))
        model_rotation=rotation@arm.mount[:3,:3].T
        phi=float(Rotation.from_matrix(model_rotation@models[0].alignment(axis).as_matrix().T).as_rotvec()@axis)
        metadata=dict(self.generator.bindings)
        metadata.update(planner_code_sha256=_sha(Path(__file__)),
            seed=self.seed,source_reference_revision=curve.reference_revision,
            rail_controls_m=rails.tolist(),rail_bounds_m=bounds[0].tolist(),
            rail_profile='cubic_Bernstein_in_normalised_new_reference_arclength',
            orientation_rotvec_world_rad=offset.tolist(),orientation_action='Exp(world_rotvec) @ seed_world_tool_rotation',
            intended_tool_rotation_world=rotation.tolist(),intended_spray_axis_world=axis.tolist(),
            virtual_outlet_extension_m=.05,source_order_preserved=True,
            source_fit_maximum_upper_bound_m=float(curve.deviation_certificate()['maximum_upper_bound_m']),
            native_ik_families=['forward_shoulder','backward_shoulder','bounded_wrist_equivalents'],
            maximum_joint_node_step_rad=self.continuity,maximum_process_point_spacing_m=self.spacing,
            sampling_structure='uniform_reference_arclength_plus_all_signed_cubic_boundaries_and_source_corners',
            heldout_seed_guard_applied=task_id in self.heldout,
            heldout_seed_guard_scope='exact target-exclusive historical q; caller also excludes target-derived initialisation provenance',
            geometry_verified=False,acceleration_and_jerk_validated=False,
            ik_search_direction='from_source_end_to_start' if reverse_search else 'from_source_start_to_end')
        if orientation_profile is not None:
            metadata.update(orientation_action='continuous_SO3_field_over_original_source_progress',
                orientation_profile_world=dict(source_u=profile_u.tolist(),rotations_world=profile_R.tolist()),
                orientation_reference_kind=orientation_profile.get('reference_kind','provided_orientation_field'))
        if interior_seed_index is not None:
            metadata.update(ik_search_direction='from_interior_entry_to_both_ends',
                entry_source_u=float(u[interior_seed_index]),entry_sample_index=interior_seed_index)
        base=dict(status='proposed',task_id=task_id,robot_id=robot_id,tool_id=tool_id,
                  reference_revision=curve.reference_revision,metadata=metadata)
        beam=[(0.,[])];scale=np.array([3.,1.,1.,1.,.5,.5,.5])
        maximum_fk=0.;maximum_axis=0.;maximum_rotation=0.
        for traversal_index,index in enumerate(order):
            point,rail=points[index],rail_profile[index]
            if rotations is not None:
                rotation=rotations[index];axis=rotation@arm.spray_axis
                model_rotation=rotation@arm.mount[:3,:3].T
                phi=float(Rotation.from_matrix(model_rotation@models[0].alignment(axis).as_matrix().T).as_rotvec()@axis)
            choices=np.vstack([model.solve(point,axis,phi,[float(rail)]) for model in models])
            if not len(choices):
                return _route(dict(base,status='kinematic_failure',failure=dict(reason='no_analytic_IK',
                    point_index=index,source_u=float(u[index]),rail_m=float(rail))))
            next_beam={}
            for cost,path in beam:
                previous=path[-1] if path else seed_q
                if interior_seed_index is not None and traversal_index==interior_seed_index+1:
                    previous=path[0]
                steps=None if not path else np.r_[np.inf,np.full(6,self.continuity)]
                ranked=self.generator.branch_ranker(choices,previous,bounds,weights=scale,
                    max_step=steps,max_results=self.beam_width)
                for q in ranked:
                    position,realized_axis,_=arm.process_point(q)
                    error=float(np.linalg.norm(position-point));axis_error=float(np.linalg.norm(realized_axis-axis))
                    rotation_error=float(np.linalg.norm(arm.tool(q)[:3,:3]-rotation))
                    maximum_fk=max(maximum_fk,error);maximum_axis=max(maximum_axis,axis_error)
                    maximum_rotation=max(maximum_rotation,rotation_error)
                    if error>1e-8 or axis_error>1e-8 or rotation_error>1e-7:
                        return _route(dict(base,status='kinematic_failure',failure=dict(
                            reason='native_FK_rejected_analytic_proposal',point_index=index,
                            source_u=float(u[index]),position_error_m=error,
                            spray_axis_error=axis_error,tool_rotation_matrix_error=rotation_error)))
                    new_cost=cost+float(np.linalg.norm((q-previous)*scale))
                    key=tuple(np.round(q,10))
                    if key not in next_beam or new_cost<next_beam[key][0]:
                        next_beam[key]=(new_cost,[*path,q])
            if not next_beam:
                return _route(dict(base,status='kinematic_failure',failure=dict(reason='continuity_or_joint_limits',
                    point_index=index,source_u=float(u[index]))))
            beam=sorted(next_beam.values(),key=lambda row:row[0])[:self.beam_width]
        if not 0<=solution_rank<len(beam):
            return _route(dict(base,status='kinematic_failure',failure=dict(
                reason='continuous_branch_rank_unavailable',requested_rank=solution_rank,available_branches=len(beam))))
        cost,path=beam[solution_rank];q=np.asarray(path)
        if interior_seed_index is not None:
            restored=np.empty_like(q)
            for traversal_index,index in enumerate(order):restored[index]=q[traversal_index]
            q=restored
        if reverse_search:q=q[::-1];u=u[::-1];points=points[::-1]
        tcp_distance_bound=np.diff(sample['arc_length_m'])
        radii=_tcp_axis_radii(arm)
        if radii is not None:
            tcp_distance_bound=np.maximum(tcp_distance_bound,
                np.abs(np.diff(q[:,0]))+np.abs(np.diff(q[:,1:],axis=0))@radii)
        durations=np.maximum.reduce((np.full(len(q)-1,.001),
            tcp_distance_bound/self.process_speed,
            np.abs(np.diff(q[:,0]))/self.rail_speed,
            np.max(np.abs(np.diff(q[:,1:],axis=0))/self.velocity_limits,axis=1)))
        times=np.r_[0.,np.cumsum(durations*1.05)]
        metadata.update(maximum_native_position_error_m=maximum_fk,
            maximum_native_spray_axis_error=maximum_axis,maximum_native_tool_rotation_error=maximum_rotation,
            joint_variation_cost=cost,continuous_branch_rank=solution_rank,available_continuous_branches=len(beam),
            time_parameterisation='piecewise_joint_linear_with_5percent_speed_margin',
            process_tcp_speed_limit_m_s=self.process_speed,rail_speed_limit_m_s=self.rail_speed,
            joint_speed_limits_rad_s=self.velocity_limits.tolist(),
            tcp_speed_bound='serial_axis_displacement_radius_bound' if radii is not None else 'reference_arc_node_bound',
            serial_axis_radii_m=None if radii is None else radii.tolist(),
            current_curve_fit_proof='continuous_Bezier_difference_control_hull_bound')
        return _route(dict(base,q=tuple(tuple(map(float,row)) for row in q),
            source_u=tuple(map(float,u)),t_s=tuple(map(float,times)),
            targets_m=tuple(tuple(map(float,row)) for row in points)))

    def verify_process(self,route,geometry_adapter,budget=None,*,edge_order=None):
        return verify_process(route,geometry_adapter,budget,curve=self.curves[route.task_id],edge_order=edge_order)

    def _solve_point_target(self,arm,target,reference_axis,previous,lo,hi,rail_reference,*,
            axis_soft_weight,validity_callback,budget_available,repair_nullspace,contact_constraints_callback,
            saved_search_state=None,search_context=None,initial_guess=None,search_provenance=None):
        """The same point IK/contact LP-QP gate; invalid work never becomes a safe node."""
        from functools import lru_cache
        from copy import deepcopy
        from scipy.optimize import least_squares
        speed=np.r_[self.rail_speed,self.velocity_limits]
        guess=np.clip(previous if initial_guess is None else initial_guess,lo+1e-10,hi-1e-10);regularizer_reference=previous.copy()
        node_observations=[];repairs=[];observation=None;contact_repair=None;raw_initial=None
        retained_branch_feedback=None;feedback_q7=None
        trust_scale=float((saved_search_state or{}).get('contact_trust_scale',1.))
        @lru_cache(maxsize=2)
        def evaluated(values):return _point_and_jacobian(arm,np.asarray(values))
        # Only the six position and direction rows vary within a point solve.
        n=len(previous)
        template=np.zeros((7+n,n))
        template[6:-1]=np.diag(.00005/speed)
        template[-1,0]=.0001
        def residual(q):
            p,a,_,_=evaluated(tuple(q))
            values=np.empty(7+n)
            values[:3]=p-target
            values[3:6]=axis_soft_weight*(a-reference_axis)
            values[6:-1]=.00005*(q-regularizer_reference)/speed
            values[-1]=.0001*(q[0]-rail_reference)
            return values
        def jacobian(q):
            _,_,linear,angular=evaluated(tuple(q))
            matrix=template.copy()
            matrix[:3]=linear
            matrix[3:6]=axis_soft_weight*angular
            return matrix
        if saved_search_state is None:
            if initial_guess is not None:
                raw_q=_state(initial_guess);inside=bool(np.all(raw_q>=lo)and np.all(raw_q<=hi))
                raw_error=float(np.linalg.norm(arm.process_point(raw_q)[0]-target))if inside else None
                raw_initial=dict(within_bounds=inside,position_error_m=raw_error,observation_id=None,
                    observation_valid=None,accepted_without_nonlinear_ik=False)
                if (inside and raw_error<=.0005 and validity_callback is not None
                        and(budget_available is None or budget_available())):
                    raw_observation=validity_callback(raw_q)
                    node_observations.append(raw_observation.get('observation_id'))
                    raw_initial.update(observation_id=raw_observation.get('observation_id'),
                        observation_valid=bool(raw_observation['valid']))
                    if raw_observation['valid']:
                        raw_initial['accepted_without_nonlinear_ik']=True
                        return dict(reason=None,q=raw_q,position_error_m=raw_error,evaluations=0,
                            observation=raw_observation,node_observations=node_observations,
                            local_redundancy_repairs=[],contact_guided_repair=None,point_search_state=None,
                            raw_initial_guess=raw_initial)
                    if budget_available is not None and not budget_available():
                        return dict(reason='search_budget_pending',q=raw_q,position_error_m=raw_error,evaluations=0,
                            observation=raw_observation,node_observations=node_observations,
                            local_redundancy_repairs=[],contact_guided_repair=None,point_search_state=None,
                            raw_initial_guess=raw_initial)
            solution=least_squares(residual,guess,jac=jacobian,bounds=(lo,hi),max_nfev=64,
                ftol=1e-9,xtol=1e-9,gtol=1e-9)
            q=solution.x;evaluations=solution.nfev
        else:
            if (search_context is None or saved_search_state.get('policy')!='unfinished_fixed_point_contact_repair/v1'
                    or saved_search_state.get('context')!=search_context
                    or saved_search_state.get('physical_scene')!=search_context['physical_scene']
                    or saved_search_state.get('whole_state_accepted')is not False
                    or validity_callback is None):
                raise ValueError('Unfinished point repair differs from this exact search context')
            q=_state(saved_search_state['q7'])
            if np.any(q<lo)or np.any(q>hi):
                raise ValueError('Unfinished point repair is outside the original continuity bounds')
            evaluations=0
        p=arm.process_point(q)[0];error=float(np.linalg.norm(p-target))
        if saved_search_state is not None and error>.0005:
            raise ValueError('Unfinished point repair no longer holds its original virtual TCP target')
        if error>.0005:
            return dict(reason='point_follow_position',q=q,position_error_m=error,
                evaluations=evaluations,node_observations=node_observations,local_redundancy_repairs=[],
                raw_initial_guess=raw_initial)
        if validity_callback is not None:
            # This is a current exact-state query/rebind, including for an
            # invalid saved search state. No old validity flag is inherited.
            observation=validity_callback(q)
            if (saved_search_state is not None
                    and observation.get('physical_scene')!=search_context['physical_scene']):
                raise ValueError('Unfinished point repair observation has a different physical scene')
            node_observations.append(observation.get('observation_id'))
            contact_repair=None
            if not observation['valid'] and repair_nullspace:
                initial_failure=observation;failed_q=q.copy();repair_q=q.copy();trials=0
                contact_repair=dict(status='pending',iterations=[],geometry_acceptance_claimed=False,
                    resumed_invalid_search_state=saved_search_state is not None,initial_trust_scale=trust_scale)
                revision_work=deepcopy((saved_search_state or{}).get('contact_revision_work'))
                if revision_work is None:
                    if saved_search_state is not None and saved_search_state.get('contact_stage_not_started')is not True:
                        raise ValueError('Contact resume requires its actual revision history, not a new sixteen-step allowance')
                    revision_work=dict(context=search_context,workflow_key=(search_provenance or{}).get('point_workflow'),
                        completed_revisions_lower_bound=0,count_is_exact=True,
                        origin='contact_after_observed_screen'if saved_search_state is not None else'new_inverse_solution_context',
                        source_lineage=[],last_completed_revision=None,accepted_improvement=None,pending_merit_trial=None,
                        retained_q7=observation['q7'],retained_trust_scale=trust_scale,retained_feedback=None)
                if (revision_work['context']!=search_context
                        or revision_work['workflow_key']!=(search_provenance or{}).get('point_workflow')
                        or revision_work['retained_q7']!=observation['q7']
                        or revision_work['retained_trust_scale']!=trust_scale):
                    raise ValueError('Contact revision work differs from the actual current basis and trust')
                contact_repair.update(completed_revisions_before=revision_work['completed_revisions_lower_bound'],
                    count_is_exact=revision_work['count_is_exact'])
                retained_error=error
                feedback=revision_work['retained_feedback'];feedback_q7=(list(observation['q7'])if feedback is not None else None)
                def reference(row):
                    return dict(search_provenance or{},observation_id=row['observation_id'],q7=list(row['q7']),
                        physical_scene=row['physical_scene'])
                def finish_trial(candidate,candidate_error,checked,step,prior_trial=None):
                    nonlocal observation,q,error,repair_q,feedback,feedback_q7,trust_scale,retained_error,trials
                    phase=(step['phase_I']['status']if 'phase_I'in step else prior_trial['hard_phase_I_status'])
                    source=dict(search_provenance or{},iteration_index=len(contact_repair['iterations'])-1)
                    if checked['valid']:
                        revision_work['completed_revisions_lower_bound']+=1;revision_work['pending_merit_trial']=None
                        revision_work['last_completed_revision']=dict(source=source,hard_phase_I_status=phase,
                            whole_state_valid=True,search_step_accepted=True,actual_checked=reference(checked),
                            original_projection_source=None if prior_trial is None else prior_trial['source'])
                        observation=checked;q=candidate;error=candidate_error;repair_q=candidate;retained_error=candidate_error
                        contact_repair.update(status='point_geometry_passed')
                        repairs.append(dict(failed_observation_id=initial_failure.get('observation_id'),
                            accepted_observation_id=checked['observation_id'],projection_trials=trials,
                            joint_change_from_failed_solution=(q-failed_q).tolist(),contact_feedback=contact_repair))
                        return False
                    if prior_trial is None:
                        revision_work['pending_merit_trial']=dict(source=source,hard_phase_I_status=phase,
                            basis_q7=repair_q.tolist(),basis_trust_scale=trust_scale,basis_feedback=feedback,
                            q7=candidate.tolist(),position_error_m=candidate_error,actual_checked=reference(checked))
                    trial_feedback=contact_constraints_callback(checked,np.column_stack((lo,hi)))
                    step['candidate_feedback_status']=trial_feedback['status']
                    if trial_feedback['status']!='ready':
                        contact_repair.update(status=trial_feedback['status']);return False
                    step.update(reference_limiting_pair_violation_m=feedback['actual_limiting_pair_violation_m'],
                        candidate_limiting_pair_merit_complete=trial_feedback['actual_limiting_pair_merit_complete'],
                        candidate_limiting_pair_violation_m=trial_feedback['actual_limiting_pair_violation_m'],
                        candidate_diagnostic_references=trial_feedback['diagnostic_references'])
                    if not trial_feedback['actual_limiting_pair_merit_complete']:
                        contact_repair.update(status='contact_diagnostic_budget_pending');return False
                    accepted=trial_feedback['actual_limiting_pair_violation_m']<feedback['actual_limiting_pair_violation_m']
                    step['search_step_accepted']=accepted
                    if accepted:
                        repair_q=candidate;observation=checked;feedback=trial_feedback;retained_error=candidate_error
                        feedback_q7=list(observation['q7'])
                    else:
                        radius=np.asarray(feedback['radius_q7'],float)
                        normalized_step_inf=float(np.max(np.abs((candidate-repair_q)/radius)))
                        trust_scale=.5*min(trust_scale,normalized_step_inf)
                        step.update(rejected_step_normalized_inf=normalized_step_inf,trust_scale_after_rejection=trust_scale)
                    revision_work['completed_revisions_lower_bound']+=1;revision_work['pending_merit_trial']=None
                    summary=dict(source=source,hard_phase_I_status=phase,whole_state_valid=False,
                        search_step_accepted=accepted,actual_checked=reference(checked),retained_q7=observation['q7'],
                        reference_limiting_pair_violation_m=step['reference_limiting_pair_violation_m'],
                        candidate_limiting_pair_violation_m=step['candidate_limiting_pair_violation_m'],
                        candidate_limiting_pair_merit_complete=True,
                        original_projection_source=None if prior_trial is None else prior_trial['source'])
                    revision_work['last_completed_revision']=summary
                    if accepted:revision_work['accepted_improvement']=summary
                    if not accepted and(np.linalg.norm((candidate-repair_q)/radius)<1e-7 or trust_scale<1e-7):
                        contact_repair.update(status='contact_point_projection_stalled');return False
                    return True
                # Each direction comes from this node's actual pair witness.
                # The same 50mm point, original limits and continuity box
                # constrain the proposal before the original geometry gate.
                if revision_work.get('terminal_status')is not None:
                    contact_repair.update(status=revision_work['terminal_status'])
                elif revision_work['completed_revisions_lower_bound']>=16:
                    contact_repair.update(status='finite_contact_revisions_exhausted')
                elif contact_constraints_callback is None:
                    contact_repair.update(status='actual_contact_callback_unavailable')
                else:
                    while revision_work['completed_revisions_lower_bound']<16:
                        pending_trial=revision_work['pending_merit_trial']
                        if pending_trial is not None:
                            if (pending_trial['basis_q7']!=repair_q.tolist()or pending_trial['basis_trust_scale']!=trust_scale):
                                raise ValueError('Pending merit trial differs from its retained basis')
                            if budget_available is not None and not budget_available():
                                contact_repair.update(status='contact_diagnostic_budget_pending');break
                            candidate=_state(pending_trial['q7'])
                            candidate_error=float(np.linalg.norm(arm.process_point(candidate)[0]-target))
                            if np.any(candidate<lo)or np.any(candidate>hi)or candidate_error>.0005:
                                raise ValueError('Previously checked contact trial differs from the fixed target/domain')
                            checked=validity_callback(candidate);node_observations.append(checked['observation_id'])
                            feedback=pending_trial['basis_feedback'];feedback_q7=repair_q.tolist()
                            step=dict(witness_observation_id=observation['observation_id'],trust_scale=trust_scale,
                                search_step_accepted=False,resumed_pending_merit_trial=pending_trial['source'],
                                checked_observation_id=checked['observation_id'],geometry_valid=bool(checked['valid']),
                                projected_position_error_m=candidate_error)
                            contact_repair['iterations'].append(step)
                            if not finish_trial(candidate,candidate_error,checked,step,pending_trial):break
                            continue
                        if budget_available is not None and not budget_available():
                            contact_repair.update(status='search_budget_pending');break
                        if feedback is None:
                            feedback=contact_constraints_callback(observation,np.column_stack((lo,hi)))
                            feedback_q7=list(observation['q7'])
                        step=dict(witness_observation_id=observation.get('observation_id'),feedback=feedback,
                            trust_scale=trust_scale,search_step_accepted=False)
                        contact_repair['iterations'].append(step)
                        if feedback['status']!='ready':
                            contact_repair.update(status=feedback['status']);break
                        if not feedback['actual_limiting_pair_merit_complete']:
                            contact_repair.update(status='contact_diagnostic_budget_pending');break
                        radius=np.asarray(feedback['radius_q7'],float)
                        A=np.asarray(feedback['A'],float);rhs=np.asarray(feedback['rhs'],float)
                        point,_,linear,_=_point_and_jacobian(arm,repair_q);point_error=target-point
                        step_lo=np.maximum(lo,repair_q-radius*trust_scale);step_hi=np.minimum(hi,repair_q+radius*trust_scale)
                        lower=(step_lo-repair_q)/radius;upper=(step_hi-repair_q)/radius
                        Aeq=linear*radius[None,:]
                        step['linear_system']=dict(linearization_q7=repair_q.tolist(),
                            A_eq=Aeq.tolist(),b_eq=point_error.tolist(),
                            normalized_step_lower=lower.tolist(),normalized_step_upper=upper.tolist(),
                            inequality_matrix='feedback.A',inequality_lower='feedback.rhs')
                        status,detail,z=_contact_projection(A,rhs,Aeq,point_error,lower,upper,
                            allow_elastic=True,budget_available=budget_available)
                        step.update(detail)
                        if status!='ready':
                            contact_repair.update(status=status);break
                        if budget_available is not None and not budget_available():
                            contact_repair.update(status='search_budget_pending');break
                        regularizer_reference=np.clip(repair_q+radius*z,step_lo+1e-10,step_hi-1e-10)
                        qp_error=float(np.linalg.norm(arm.process_point(regularizer_reference)[0]-target))
                        step.update(qp_proposal_position_error_m=qp_error,
                            nonlinear_point_restore_applied=qp_error>.0005)
                        if qp_error<=.0005:
                            # Keep the contact-constrained QP displacement when
                            # it already meets the existing point tolerance.
                            # The unchanged full geometry gate still decides.
                            candidate=regularizer_reference.copy();candidate_error=qp_error
                        else:
                            def point_at(values):
                                p,_,J,_=evaluated(tuple(values));return p,J
                            restored=nonlinear_contact_step(point_at,target,repair_q,radius,z,
                                lower,upper,A,rhs,maximum_iterations=48)
                            step['nonlinear_contact_step']=restored
                            if restored['status']!='nonlinear_contact_step_proposed':
                                contact_repair.update(status='nonlinear_contact_step_unsolved');break
                            candidate=np.asarray(restored['q'],float);candidate_error=restored['position_error_m']
                        step.update(projected_position_error_m=candidate_error)
                        if candidate_error>.0005:
                            contact_repair.update(status='contact_point_projection_failed');break
                        if budget_available is not None and not budget_available():
                            contact_repair.update(status='search_budget_pending');break
                        checked=validity_callback(candidate);trials+=1
                        node_observations.append(checked.get('observation_id'))
                        step.update(checked_observation_id=checked.get('observation_id'),geometry_valid=bool(checked['valid']))
                        if not finish_trial(candidate,candidate_error,checked,step):break
                    else:contact_repair.update(status='finite_contact_revisions_exhausted')
                revision_work.update(retained_q7=list(observation['q7']),retained_trust_scale=trust_scale,
                    retained_feedback=(feedback if feedback_q7==observation['q7']and feedback is not None
                        and feedback['status']=='ready'and feedback['actual_limiting_pair_merit_complete']else None))
                contact_repair.update(contact_revision_work=revision_work,
                    completed_revisions=revision_work['completed_revisions_lower_bound'],
                    last_completed_revision=revision_work['last_completed_revision'],
                    accepted_improvement=revision_work['accepted_improvement'])
                q=repair_q.copy();error=retained_error
                contact_repair.update(retained_search_observation_id=observation.get('observation_id'),
                    retained_search_trust_scale=trust_scale)
                if (not observation['valid']and feedback is not None and feedback['status']=='ready'
                        and feedback['actual_limiting_pair_merit_complete']
                        and feedback_q7==observation['q7']):
                    retained_branch_feedback=dict(q7=list(observation['q7']),
                        observation_id=observation['observation_id'],physical_scene=observation['physical_scene'],
                        linear_constraints=feedback['linear_constraints'],diagnostic_references=feedback['diagnostic_references'])
                # Preserve the real hard infeasibility of this retained pose for
                # the existing unfixed-entry SVD fallback after stalled search.
                last_step=contact_repair['iterations'][-1]if contact_repair['iterations']else None
                last_completed=revision_work['last_completed_revision']
                if (contact_repair['status']in('finite_contact_revisions_exhausted','contact_point_projection_stalled')
                        and((last_step is not None and last_step.get('phase_I',{}).get('status')==2
                                and not last_step['search_step_accepted'])or(last_completed is not None
                            and last_completed['hard_phase_I_status']==2 and not last_completed['search_step_accepted']))):
                    contact_repair.update(search_termination=contact_repair['status'],
                        status='contact_point_linearization_infeasible')
        if contact_repair is not None and 'contact_revision_work'in contact_repair:
            contact_repair['contact_revision_work']['terminal_status']=(None if contact_repair['status']in(
                'search_budget_pending','contact_diagnostic_budget_pending')else contact_repair['status'])
        pending_search=None
        if (search_context is not None and observation is not None and not observation['valid']
                and contact_repair is not None and contact_repair['status']in(
                    'search_budget_pending','contact_diagnostic_budget_pending')):
            pending_search=dict(policy='unfinished_fixed_point_contact_repair/v1',context=search_context,
                q7=list(map(float,observation['q7'])),observation_id=observation.get('observation_id'),
                physical_scene=observation['physical_scene'],whole_state_accepted=False,
                validity_inherited=False,contact_status=contact_repair['status'],contact_trust_scale=trust_scale,
                contact_revision_work=revision_work,
                initialization=(saved_search_state.get('initialization')if saved_search_state is not None
                    else'current_point_inverse_solution'),
                warm_seed_source=(saved_search_state.get('warm_seed_source')if saved_search_state is not None else None))
        return dict(reason=None if observation is None or observation['valid'] else 'point_follow_body_or_self_clearance',
            q=q,position_error_m=error,evaluations=evaluations,observation=observation,
            node_observations=node_observations,local_redundancy_repairs=repairs,
            contact_guided_repair=contact_repair,point_search_state=pending_search,raw_initial_guess=raw_initial,
            retained_branch_feedback=retained_branch_feedback)

    def generate_entry_follow(self,task_id,robot_id,tool_id,anchor,entry_u,rail_controls,*,
            anchor_input,profile_id,physical_scene,initial_q7,initial_tool_symbol,
            validity_callback,edge_callback,budget_available,contact_constraints_callback,
            work_states,saved_state=None,axis_soft_weight=.0001,repair_nullspace=True,orientation_profile=None,
            hard_predecessor_only=False,search_provenance=None,air_entry_path=None,entry_progress=None):
        """Closed-gun continuation on an exact straight line or explicit current-scene polyline."""
        from air_entry_path import validate_air_entry_path, bind_air_entry_path, point_at_fraction, target_fractions
        curve=self.curves[task_id];arm=self.generator.arm(robot_id,tool_id)
        anchor_arm=self.generator.arm(robot_id,anchor['tool_symbol'])
        if not np.array_equal(arm.mount,anchor_arm.mount):
            raise ValueError('Entry continuation cannot replace the physical tool mount')
        initial_path=anchor['initial_air_path'];start=_state(anchor['q7'])
        if (initial_path is None or not np.array_equal(initial_path['q7'][0],initial_q7)
                or initial_path['source_tool_symbol']!=initial_tool_symbol
                or not np.array_equal(initial_path['q7'][-1],start)
                or initial_path['tool_symbols'][-1]!=anchor['tool_symbol']
                or any(initial_path.get('glue_on',[]))):
            raise ValueError('Actual retained initial-to-anchor gun-off path is required')
        sample=_reference_samples(curve,self.spacing,(float(entry_u),))
        index=int(np.argmin(np.abs(sample['u']-float(entry_u))));entry_u=float(sample['u'][index])
        target=np.asarray(sample['points_m'][index]);origin=arm.process_point(start)[0]
        path=(None if air_entry_path is None else validate_air_entry_path(air_entry_path,
            origin_point_m=origin.tolist(),target_point_m=target.tolist(),spacing_m=self.spacing))
        path_length_m=float(np.linalg.norm(target-origin)) if path is None else path['total_length_m']
        count=max(1,math.ceil(float(np.linalg.norm(target-origin))/self.spacing)) if path is None else path['nominal_step_count']
        bounds=np.vstack((self.generator.config['rail_bounds_m'][robot_id],arm.limits_rad))
        start_rotation=arm.tool(start)[:3,:3]
        target_rotation=(Slerp(np.asarray(orientation_profile['source_u']),Rotation.from_matrix(
            np.asarray(orientation_profile['rotations_world'])))([entry_u]).as_matrix()[0]
            if orientation_profile is not None else start_rotation)
        soft_rotations=Slerp([0.,1.],Rotation.from_matrix(np.stack((start_rotation,target_rotation))))
        arc=float(sample['arc_progress'][index]);weights=np.array([(1.-arc)**3,3.*arc*(1.-arc)**2,3.*arc*arc*(1.-arc),arc**3])
        target_rail=float(weights@np.asarray(rail_controls,float))
        binding=dict(policy='verified_anchor_closed_gun_point_continuation/v1',task_id=task_id,
            robot_id=robot_id,tool_symbol=tool_id,anchor_q7=start.tolist(),
            profile_id=profile_id,physical_scene=physical_scene,
            source_initial_q7=list(initial_q7),source_initial_tool_symbol=initial_tool_symbol,
            reference_revision=curve.reference_revision,entry_source_u=entry_u,
            origin_point_m=origin.tolist(),target_point_m=target.tolist(),step_count=count,
            entry_soft_rotation_world=target_rotation.tolist(),entry_soft_rail_m=target_rail,
            actual_initial_prefix_sampling_inherited=False,actual_initial_prefix_time_inherited=False)
        binding=bind_air_entry_path(binding,path)
        restored_search_prior=None
        if saved_state is not None:
            core={key:value for key,value in binding.items()if key not in('entry_soft_rotation_world','entry_soft_rail_m')}
            if any(saved_state.get(key)!=value for key,value in core.items()):
                raise ValueError('Entry work state changed physical binding, exact anchor or original target')
            restored_search_prior=dict(source='saved_exact_entry_work_state',
                requested_rotation_world=target_rotation.tolist(),requested_rail_m=target_rail,
                applied_rotation_world=saved_state['entry_soft_rotation_world'],applied_rail_m=saved_state['entry_soft_rail_m'],
                physical_and_original_target_binding_unchanged=True)
            target_rotation=np.asarray(saved_state['entry_soft_rotation_world']);target_rail=float(saved_state['entry_soft_rail_m'])
            soft_rotations=Slerp([0.,1.],Rotation.from_matrix(np.stack((start_rotation,target_rotation))))
            binding.update(entry_soft_rotation_world=target_rotation.tolist(),entry_soft_rail_m=target_rail)
        stage_id=fingerprint(binding);cached=work_states.get(stage_id)
        if cached is not None:
            return dict(cached,current_output_exact_entry_stage_reused=True)
        nominal_fractions=([i/count for i in range(count+1)] if path is None else list(target_fractions(path)))
        work=dict(binding,q7=[start.tolist()],fraction=[0.],time_s=[0.],edges=[],pending_edge=None,
            refinement_fractions=[],dense_refinement_feedback=[],
            closed_gun=True,complete=False,accepted=False,joint_verified=False)
        if saved_state is not None:
            if any(saved_state.get(k)!=v for k,v in binding.items()):
                raise ValueError('Entry work state differs from current exact anchor, outlet or original target')
            work=json.loads(json.dumps(saved_state))
            qs=np.asarray(work['q7'],float);fractions=np.asarray(work['fraction'],float)
            refined=work.setdefault('refinement_fractions',[])
            if (not np.isfinite(refined).all()or refined!=sorted(set(refined))
                    or any(not 0.<value<1. for value in refined)):
                raise ValueError('Invalid entry dense-refinement targets')
            targets=sorted(set(nominal_fractions+refined))
            if (qs.shape!=(len(fractions),7)or not np.isfinite(qs).all()or not np.isfinite(fractions).all()
                    or len(work['edges'])!=len(qs)-1 or len(work['time_s'])!=len(qs)
                    or not np.array_equal(qs[0],start)or fractions.tolist()!=targets[:len(qs)]
                    or len(qs)>len(targets)):raise ValueError('Invalid continuous entry work-state prefix')
            for i,edge in enumerate(work['edges']):
                if (edge['q7']!=qs[i:i+2].tolist()or edge['time_s'][0]!=0.
                        or abs(edge['time_s'][1]-(work['time_s'][i+1]-work['time_s'][i]))>1e-12):
                    raise ValueError('Entry edge no longer matches its saved continuous prefix')
        work['current_anchor_reference']=dict(anchor_id=anchor['anchor_id'],anchor_input=str(anchor_input),
            anchor_path_sha256=fingerprint(initial_path),initial_prefix_current_sampling_verified=False)
        # For this method, a committed fraction1 remains historical fact while current callbacks may still be pending.
        work['complete']=bool(hard_predecessor_only and work.get('complete')is True)
        if hard_predecessor_only:work['current_entry_resampling_complete']=False
        if restored_search_prior is not None:work['restored_search_prior']=restored_search_prior
        qualified=[];repairs=[]
        provenance=dict(process_modes_file=None,observation_file=None)
        if search_provenance is not None:provenance.update(search_provenance)
        def observed_reference(row):
            return dict(row.get('observation_source',provenance),observation_id=row['observation_id'],
                q7=list(row['q7']),valid=bool(row['valid']),physical_scene=row['physical_scene'])
        if hard_predecessor_only:work['hard_predecessor_method']='valid_prefix_hard_step/v1'
        def answer(status,reason=None):
            result=dict(status=status,reason=reason,work_state=work,qualified_edges=qualified,
                contact_repairs=repairs,entry_source_u=entry_u,accepted=False,joint_verified=False)
            if status=='entry_complete':work_states[stage_id]=json.loads(json.dumps(result))
            return result
        if not budget_available():return answer('search_pending','search_budget_pending')
        row=validity_callback(start)
        if not row['valid']:return answer('geometry_guided_failure','entry_anchor_not_currently_valid')
        # Rebind old edge samples through the current exact-state observation cache.
        # Their prior observation IDs are not imported into this run's evidence.
        for edge in work['edges']:
            checked=edge_callback(np.asarray(edge['q7'][0]),np.asarray(edge['q7'][1]),edge.get('sampling_state'))
            edge['sampling_state']=checked['sampling_state']
            qualified.extend(checked['qualified_paths'])
            if checked['status']!='passed':return answer(checked['status'],checked['reason'])
        while work['fraction'][-1]<1.:
            if not budget_available():return answer('search_pending','search_budget_pending')
            targets=sorted(set(nominal_fractions+work['refinement_fractions']))
            fraction=next(value for value in targets if value>work['fraction'][-1])
            previous=np.asarray(work['q7'][-1]);point=(origin+(target-origin)*fraction if path is None else np.asarray(point_at_fraction(path,fraction)))
            pending=work.get('pending_edge')
            if pending is not None:
                if pending['fraction']!=fraction or pending['target_point_m']!=point.tolist():
                    raise ValueError('Pending entry edge is not the next exact point target')
                candidate=np.asarray(pending['q7']);point_result=pending['point_result']
            else:
                delta=np.r_[.10,np.full(6,self.continuity)]
                lo=np.maximum(bounds[:,0],previous-delta);hi=np.minimum(bounds[:,1],previous+delta)
                axis=soft_rotations([fraction]).as_matrix()[0]@arm.spray_axis
                rail_reference=float((1.-fraction)*start[0]+fraction*target_rail)
                if hard_predecessor_only:
                    identity=dict(entry_binding=binding,parent_fraction=float(work['fraction'][-1]),
                        parent_q7=previous.tolist(),target_fraction=fraction)
                    context=dict(profile_id=profile_id,physical_scene=physical_scene,robot_id=robot_id,tool_id=tool_id,
                        reference_revision=curve.reference_revision,entry_source_u=entry_u,entry_fraction=fraction,
                        target_m=point.tolist(),lower_q7=lo.tolist(),upper_q7=hi.tolist())
                    action=work.get('hard_predecessor_step')
                    if action is None or action['identity']!=identity:
                        action=dict(identity=identity,context=context,scope='closed_gun_entry_hard_step',phase='feedback',
                            source=provenance,hard_contact_constraints=True,whole_state_accepted=False,phase_I=None,phase_I_source=None)
                        work['hard_predecessor_step']=action
                    elif action['context']!=context:raise ValueError('Entry hard step changed its original target or bounds')
                    recoverable=('actual_limiting_pair_unavailable','nonlinear_point_tolerance_not_met')
                    if action['phase']=='done'and action.get('status')not in recoverable:
                        return answer('geometry_guided_failure','entry_hard_step_already_completed_without_progress')
                    observations=[];point_result=None
                    if action['phase']!='done':
                        outcome,point_result=_solve_predecessor_hard_step(arm,action,context,previous,
                            robot_id=robot_id,tool_id=tool_id,validity_callback=validity_callback,contact_constraints_callback=contact_constraints_callback,
                            budget_available=budget_available,provenance=provenance,observed_reference=observed_reference,
                            node_observations=observations)
                        action['current_node_observation_ids']=observations
                        if outcome=='pending':return answer('search_pending','entry_hard_step_budget_pending')
                    else:outcome='failed'
                    if outcome!='passed' and action.get('status')in recoverable:
                        # Missing pair or nonlinear drift is not proof of target infeasibility.
                        # Preserve the original hard action and use the existing point solver.
                        if not budget_available():return answer('search_pending','entry_projection_budget_pending')
                        parent_row=validity_callback(previous)
                        if (parent_row['q7']!=previous.tolist()or parent_row['robot_id']!=robot_id
                                or parent_row['tool_symbol']!=tool_id or parent_row['physical_scene']!=physical_scene):
                            raise ValueError('Entry projection requires the exact current parent')
                        if parent_row['valid']is not True:
                            return answer('geometry_guided_failure','entry_projection_parent_not_currently_valid')
                        projection_context=dict(context,entry_binding=binding,parent_q7=previous.tolist(),
                            parent_fraction=float(work['fraction'][-1]),reference_axis_world=axis.tolist(),
                            rail_reference_m=rail_reference,axis_soft_weight=float(axis_soft_weight),
                            motion_phase='closed_gun_entry')
                        recovery=action.get('point_projection_recovery')
                        if recovery is None:
                            recovery=dict(policy='valid_parent_lazy_contact_projection/v1',context=projection_context,
                                phase='pending',point_search_state=None,source=provenance,
                                initial_guess_q7=(action['q7'] if action['status']=='nonlinear_point_tolerance_not_met' else None))
                            action['point_projection_recovery']=recovery
                        elif recovery['context']!=projection_context:
                            raise ValueError('Entry projection changed its original target, parent or domain')
                        if recovery['phase'] in ('passed','failed'):
                            point_result=dict(recovery['result'],q=np.asarray(recovery['result']['q'],float))
                        else:
                            point_result=self._solve_point_target(arm,point,axis,previous,lo,hi,rail_reference,
                                axis_soft_weight=axis_soft_weight,validity_callback=validity_callback,
                                budget_available=budget_available,repair_nullspace=repair_nullspace,
                                contact_constraints_callback=contact_constraints_callback,
                                saved_search_state=recovery['point_search_state'],search_context=projection_context,
                                initial_guess=(None if recovery.get('initial_guess_q7')is None else np.asarray(recovery['initial_guess_q7'],float)),
                                search_provenance=provenance)
                            recovery['point_search_state']=point_result.get('point_search_state')
                            record=dict(point_result,q=point_result['q'].tolist())
                            recovery['result']=record
                            observed=point_result.get('observation')
                            passed=(point_result['reason']is None and observed is not None and observed['valid']is True
                                and point_result['position_error_m']<=.0005)
                            pending=(recovery['point_search_state']is not None or not budget_available()
                                or point_result['reason']=='search_budget_pending'
                                or observed is None and point_result['reason']is None)
                            recovery['phase']='passed'if passed else'pending'if pending else'failed'
                        if recovery['phase']=='pending':
                            return answer('search_pending','entry_projection_contact_pending')
                        outcome='passed'if recovery['phase']=='passed'else'failed'
                    if outcome!='passed':return answer('geometry_guided_failure',
                        (point_result or{}).get('reason')or action.get('status')or'entry_point_projection_failed')
                    point_result['node_observations']=list(dict.fromkeys(observations+point_result['node_observations']))
                else:
                    point_context=(None if path is None else dict(profile_id=profile_id,physical_scene=physical_scene,
                        robot_id=robot_id,tool_id=tool_id,entry_binding=binding,entry_fraction=fraction,
                        predecessor_q7=previous.tolist(),target_m=point.tolist(),lower_q7=lo.tolist(),upper_q7=hi.tolist(),
                        reference_axis_world=axis.tolist(),rail_reference_m=rail_reference,
                        axis_soft_weight=float(axis_soft_weight),motion_phase='closed_gun_entry'))
                    hint = None
                    if work.get('contact_direction') and not work.get('entry_point_search_state'):
                        hint = tangent_entry_seed(arm,previous,point,lo,hi,work['contact_direction'],
                                                  np.r_[self.rail_speed,self.velocity_limits])
                    point_result=self._solve_point_target(arm,point,axis,previous,lo,hi,rail_reference,
                        axis_soft_weight=axis_soft_weight,validity_callback=validity_callback,
                        budget_available=budget_available,repair_nullspace=repair_nullspace,
                        contact_constraints_callback=contact_constraints_callback,initial_guess=hint,
                        saved_search_state=work.get('entry_point_search_state')if path is not None else None,
                        search_context=point_context,search_provenance=provenance)
                    if hint is not None:
                        stats=work.setdefault('tangent_search',dict(proposed=0,point_passed=0))
                        stats['proposed']+=1
                        raw=point_result.get('raw_initial_guess')or{}
                        stats['point_passed']+=int(bool(raw.get('accepted_without_nonlinear_ik')))
                    if path is not None:work['entry_point_search_state']=point_result.get('point_search_state')
                repairs.append(dict(fraction=fraction,target_point_m=point.tolist(),
                    contact_guided_repair=point_result.get('contact_guided_repair'),
                    node_observations=point_result['node_observations'],
                    position_error_m=point_result['position_error_m']))
                if point_result['reason'] is not None:
                    work['last_point_failure']=dict(fraction=fraction,reason=point_result['reason'],
                        position_error_m=point_result['position_error_m'],
                        contact_guided_repair=point_result.get('contact_guided_repair'))
                    contact=point_result.get('contact_guided_repair')or{};revisions=contact.get('iterations',[])
                    if (contact.get('status')=='contact_point_linearization_infeasible'and revisions
                            and revisions[-1].get('phase_I',{}).get('status')==2 and budget_available()):
                        left=float(work['fraction'][-1]);midpoint=(left+fraction)/2.
                        target_step_m=path_length_m*(midpoint-left)
                        insertable=left<midpoint<fraction and midpoint not in targets and target_step_m>.0005
                        work.setdefault('point_refinement_feedback',[]).append(dict(work['last_point_failure'],
                            source_fraction=left,target_fraction=fraction,proposed_midpoint=midpoint,
                            virtual_target_step_m=target_step_m,inserted=insertable,
                            invalid_search_q_not_a_safe_node=True))
                        if insertable:
                            work['refinement_fractions']=sorted([*work['refinement_fractions'],midpoint])
                            continue
                    return answer('search_pending'if not budget_available()else'geometry_guided_failure',
                        'search_budget_pending'if not budget_available()else point_result['reason'])
                candidate=point_result['q']
                pending=dict(fraction=fraction,target_point_m=point.tolist(),q7=candidate.tolist(),
                    point_result=dict(position_error_m=point_result['position_error_m'],
                        node_observations=point_result['node_observations']),sampling_state=None)
                work['pending_edge']=pending
                if not hard_predecessor_only:
                    direction=entry_contact_direction(point_result.get('contact_guided_repair'),candidate)
                    if direction:pending['contact_direction']=direction
            checked=edge_callback(previous,candidate,pending.get('sampling_state'))
            qualified.extend(checked['qualified_paths']);pending['sampling_state']=checked['sampling_state']
            if checked['status']!='passed':
                if checked['status']!='geometry_guided_failure':
                    return answer(checked['status'],checked['reason'])
                if hard_predecessor_only and work.get('hard_predecessor_step')is not None:
                    work['hard_predecessor_step']['dense_status']='geometry_guided_failure'
                    work['hard_predecessor_step']['dense_failure']=checked.get('failure')
                failure=checked.get('failure')or{};sampling=checked.get('sampling_state')or{}
                sample_index=failure.get('sample_index');subdivisions=sampling.get('subdivisions')
                left=float(work['fraction'][-1]);inserted=None
                if (type(sample_index)is int and type(subdivisions)is int
                        and 0<sample_index<subdivisions):
                    proposed=left+(fraction-left)*(sample_index/subdivisions)
                    if left<proposed<fraction and proposed not in targets:inserted=proposed
                work.setdefault('dense_refinement_feedback',[]).append(dict(
                    source_fraction=left,target_fraction=fraction,source_q7=previous.tolist(),
                    target_q7=candidate.tolist(),sample_index=sample_index,subdivisions=subdivisions,
                    failure=failure,inserted_fraction=inserted,
                    failed_edge_sampling_inherited=False,invalid_sample_q_not_a_safe_node=True))
                # The failed edge is not a reusable budget cursor. Its real
                # interior witness becomes a new TCP target on the same bound path segment.
                work['pending_edge']=None
                if inserted is None:
                    return answer('geometry_guided_failure','entry_dense_witness_not_a_new_strict_interior_fraction')
                work['refinement_fractions']=sorted([*work['refinement_fractions'],inserted])
                continue
            if pending.get('contact_direction'):
                work['contact_direction']=pending['contact_direction']
            work['edges'].append(dict(q7=[previous.tolist(),candidate.tolist()],
                time_s=[0.,checked['duration_s']],sampling_state=checked['sampling_state']))
            work['q7'].append(candidate.tolist());work['fraction'].append(fraction)
            work['time_s'].append(work['time_s'][-1]+checked['duration_s']);work['pending_edge']=None
            if entry_progress is not None:
                entry_progress(len(work['edges']),len(targets)-1,fraction)
        work['complete']=True
        if hard_predecessor_only:work['current_entry_resampling_complete']=True
        return answer('entry_complete')

    def generate_point_follow(self,task_id,robot_id,tool_id,seed_q,rail_controls,*,
            seed_progress=0.,orientation_profile=None,axis_soft_weight=.0001,
            validity_callback=None,budget_available=None,repair_nullspace=False,backtrack_branches=False,
            required_progress_u=(),global_entry_search=False,saved_partial=None,contact_constraints_callback=None,fixed_entry_q=None,
            saved_search_state=None,point_search_context=None,observed_failure_seed=None,recompute_saved_source_u=(),search_provenance=None,
            point_progress=None,try_facing_seed=False,entry_direction=None,interval_model=None,projected_entry=False,
            try_transverse_entry=False,transverse_after_screen=False):
        """Track the real 50mm point; optional saved nodes never inherit edge acceptance."""
        from functools import lru_cache
        from copy import deepcopy
        from scipy.optimize import least_squares
        curve=self.curves[task_id];arm=self.generator.arm(robot_id,tool_id)
        seed_q=_state(seed_q);bounds=np.vstack((self.generator.config['rail_bounds_m'][robot_id],arm.limits_rad))
        ordinary_work=deepcopy((saved_partial or{}).get('ordinary_branch_work'))
        point_predecessor_action=deepcopy((saved_partial or{}).get('point_predecessor_qp_action'))
        rollback_u=()if ordinary_work is None else(*ordinary_work['parent_prefix']['source_u'],ordinary_work['failed_source_u'],
            *(()if ordinary_work.get('continuation_stage')is None else(ordinary_work['continuation_stage']['context']['source_u'],)))
        saved_u=(*(()if saved_partial is None else tuple(saved_partial['source_u'])),*rollback_u,
            *(()if point_predecessor_action is None else(point_predecessor_action['identity']['context']['source_u'],)))
        projected_entry=(projected_entry and not saved_partial and fixed_entry_q is None and seed_progress==0.
                         and interval_model is not None and validity_callback is not None
                         and contact_constraints_callback is not None and not recompute_saved_source_u)
        sample=_reference_samples(curve,min(.003,self.spacing) if projected_entry else self.spacing,(float(seed_progress),*required_progress_u,*saved_u),
            protected_u=(float(seed_progress),)if ordinary_work is None else None)
        u=sample['u'];points=sample['points_m'];retained_u=set(map(float,u));replaced_work=[]
        if ordinary_work is None:
            if saved_search_state is not None and saved_search_state['context']['source_u']not in retained_u:
                replaced_work.append(dict(kind='fixed_point_search',context=saved_search_state['context'],
                    observation_source=saved_search_state.get('observation_source'),unfinished_work_marked_complete=False))
                saved_search_state=None
            if point_predecessor_action is not None and point_predecessor_action['identity']['context']['source_u']not in retained_u:
                replaced_work.append(dict(kind='point_predecessor_qp_action',identity=point_predecessor_action['identity'],
                    prior_phase=point_predecessor_action['phase'],source=point_predecessor_action['source'],
                    unfinished_work_marked_complete=False))
                point_predecessor_action=None
            if observed_failure_seed is not None and(observed_failure_seed['source_u']not in retained_u or
                    any(value not in retained_u for value in observed_failure_seed['source'].get('joint_edge',{}).get('source_u',[]))):
                replaced_work.append(dict(kind='observed_failure_initialization',source=observed_failure_seed['source'],
                    source_u=observed_failure_seed['source_u'],unfinished_work_marked_complete=False))
                observed_failure_seed=None
        s=sample['arc_progress'];basis=np.stack(((1-s)**3,3*s*(1-s)**2,3*s*s*(1-s),s**3),axis=1)
        rails=basis@np.asarray(rail_controls,float)
        rotations=(Slerp(np.asarray(orientation_profile['source_u']),Rotation.from_matrix(
            np.asarray(orientation_profile['rotations_world'])))(u).as_matrix()
            if orientation_profile is not None else np.repeat(arm.tool(seed_q)[None,:3,:3],len(u),axis=0))
        entry=int(np.argmin(np.abs(u-float(seed_progress))))
        recompute=set(map(float,recompute_saved_source_u))
        if ordinary_work is None:
            recompute.difference_update(sample['rejected_optional_source_u'])
            if any(row['kind']=='observed_failure_initialization'for row in replaced_work):recompute.clear()
        if float(u[entry])in recompute or not recompute.issubset(retained_u):
            raise ValueError('Recomputed saved nodes must be existing samples outside the fixed entry')
        order=[*range(entry,-1,-1),*range(entry+1,len(u))];states=np.empty((len(u),7))
        metadata=dict(self.generator.bindings,planner_code_sha256=_sha(Path(__file__)),
            source_reference_revision=curve.reference_revision,source_order_preserved=True,
            virtual_outlet_extension_m=.05,orientation_action='point_constrained_redundant_continuation',
            orientation_reference_kind='soft_historical_or_entry_tool_axis',axis_soft_weight=axis_soft_weight,
            rail_reference_kind='soft_cubic_Bernstein_profile',rail_controls_m=list(map(float,rail_controls)),
            rail_bounds_m=bounds[0].tolist(),full_tool_rotation_constrained=False,
            entry_source_u=float(u[entry]),entry_sample_index=entry,
            entry_search_domain='registered_axes'if global_entry_search else'local_seed_neighborhood',
            maximum_joint_node_step_rad=self.continuity,maximum_process_point_spacing_m=self.spacing,
            verification_feedback_progress_u=list(map(float,required_progress_u)),
            recompute_saved_source_u=sorted(recompute),
            restoration_source_resolution=dict(
                optional_source_resolution_m=sample['optional_source_resolution_m'],
                rejected_optional_source_u=sample['rejected_optional_source_u'],
                ordinary_transaction_unchanged=ordinary_work is not None,
                old_q_candidates_or_edges_not_inherited_as_verified=True,replaced_work=replaced_work),
            local_redundancy_repair_method='actual_finite_contact_constrained_point_projection',
            geometry_verified=False,acceleration_and_jerk_validated=False)
        base=dict(status='proposed',task_id=task_id,robot_id=robot_id,tool_id=tool_id,
            reference_revision=curve.reference_revision,metadata=metadata)
        previous=seed_q.copy();maximum_error=0.;node_observations=[];completed_indices=[];repairs=[]
        branch_repairs=[];tried_branch_seeds=set();branch_projections=0
        active_branch=None;branch_depth_trials={};free_entry_work=None;free_entry_terminal=None
        ordinary_terminals=[]
        metadata['point_predecessor_qp_actions']=[]
        if point_predecessor_action is not None:metadata['point_predecessor_qp_action']=deepcopy(point_predecessor_action)
        closed_ordinary=list((saved_partial or{}).get('ordinary_branch_terminals',[]))
        metadata['ordinary_branch_terminals']=ordinary_terminals
        branch_binding=dict(point_context=point_search_context,reference_revision=curve.reference_revision,
            entry_source_u=float(u[entry]),rail_controls_m=list(map(float,rail_controls)),
            orientation_profile=orientation_profile,axis_soft_weight=float(axis_soft_weight),
            axis_bounds=bounds.tolist(),global_entry_search=bool(global_entry_search),
            fixed_entry_q7=None if fixed_entry_q is None else list(map(float,fixed_entry_q)))
        provenance=dict(process_modes_file=None,observation_file=None)
        if search_provenance is not None:provenance.update(search_provenance)
        def observed_reference(row):
            return None if row is None else dict(row.get('observation_source',provenance),observation_id=row['observation_id'],
                q7=list(row['q7']),valid=bool(row['valid']),physical_scene=row['physical_scene'])
        def progress():
            return dict(binding=branch_binding,projection_trials=branch_projections,
                depth_trials=[dict(failed_source_u=key[0][0],predecessor_key=list(key[0][1]),
                    parent_source_u=key[1],count=value)for key,value in branch_depth_trials.items()],
                tried_seeds=[[key[0],list(key[1]),*key[2:]]for key in tried_branch_seeds])
        def restore_progress(saved):
            nonlocal branch_projections
            if saved['binding']!=branch_binding:raise ValueError('Ordinary branch counters have a different execution binding')
            branch_projections=int(saved['projection_trials'])
            branch_depth_trials.update({((row['failed_source_u'],tuple(row['predecessor_key'])),row['parent_source_u']):row['count']
                for row in saved['depth_trials']})
            tried_branch_seeds.update((row[0],tuple(row[1]),*row[2:])for row in saved['tried_seeds'])
        saved_progress=(saved_partial or{}).get('branch_search_progress')
        if saved_progress is not None:restore_progress(saved_progress)
        if ordinary_work is not None:
            if ordinary_work['binding']!=branch_binding:raise ValueError('Ordinary branch work differs from the current physical/curve field')
            restore_progress(ordinary_work['progress'])
            branch_repairs=deepcopy(ordinary_work['branch_records'])
            # Keep the actual transaction intact even if the current rebind pauses before completion.
            active_branch=deepcopy(ordinary_work['active'])
        def snapshot():
            return dict(source_u=[float(u[i])for i in completed_indices],q7=[states[i].tolist()for i in completed_indices],
                repairs=[dict(row,observation_source=row.get('observation_source',provenance))for row in repairs])
        def restore_prefix(prefix):
            # Only actual initialized rows are restored; a new mandatory sample interrupts the prefix.
            mapping=dict(zip(prefix['source_u'],prefix['q7']));completed_indices.clear()
            for i in order:
                if float(u[i])not in mapping:break
                states[i]=mapping[float(u[i])];completed_indices.append(i)
            repairs[:]=deepcopy(prefix['repairs'])
            saved_points.update({value:np.asarray(q,float)for value,q in mapping.items()})
            return len(completed_indices),states[order[len(completed_indices)-1]].copy()if completed_indices else seed_q.copy()
        def ordinary_identity(work):
            prefix=work['parent_prefix'];root=work['failure_state']
            return [work['binding'],work['context'],prefix['source_u'],prefix['q7'],root['q7'],work['recipe']]
        def synchronize_work():
            if ordinary_work is not None:
                ordinary_work['progress']=progress();ordinary_work['branch_records']=deepcopy(branch_repairs)
                ordinary_work['active']=None if active_branch is None else deepcopy(active_branch)
        def finish_ordinary(reason,observation=None):
            nonlocal ordinary_work
            if ordinary_work is None:return
            synchronize_work()
            ordinary_terminals.append(dict(reason=reason,ordinary_branch_work=deepcopy(ordinary_work),
                actual_terminal_observation=observed_reference(observation),source=provenance))
            ordinary_work=None
        interval_stall=(saved_partial or {}).get('interval_stall')
        terminal_stall=(saved_partial or {}).get('terminal_stall')
        def retain_transverse_prior(q):
            # Do not pull the wrist back towards the parked tool direction
            # once a transversal entry has passed the current body checks.
            rails[:]=q[0]
            rotations[:]=arm.tool(q)[:3,:3]
            metadata['transverse_entry_prior_q7']=q.tolist()
        if (saved_partial or {}).get('transverse_entry_prior_q7') is not None:
            retain_transverse_prior(_state(saved_partial['transverse_entry_prior_q7']))
        def partial_nodes():
            synchronize_work();indices=sorted(completed_indices)
            result=dict(q7=states[indices].tolist(),source_u=u[indices].tolist(),
                entry_source_u=float(u[entry]),entry_sample_index=entry,
                geometry_checked_nodes_only=True,dense_verification_complete=False,
                initial_anchor_connection_verified=False,original_process_order_preserved=True,
                branch_search_progress=progress())
            if 'transverse_entry_prior_q7' in metadata:
                result['transverse_entry_prior_q7']=metadata['transverse_entry_prior_q7']
            if ordinary_work is not None:result['ordinary_branch_work']=deepcopy(ordinary_work)
            if point_predecessor_action is not None:result['point_predecessor_qp_action']=deepcopy(point_predecessor_action)
            if interval_stall is not None:result['interval_stall']=interval_stall
            if terminal_stall is not None:result['terminal_stall']=terminal_stall
            return result
        def rollback_ordinary(reason,witness=None):
            nonlocal active_branch
            trial=active_branch;record=branch_repairs[trial['record_index']]
            record.update(status='rejected_without_forward_progress',rollback_reason=reason,
                continuation_failed_observation=observed_reference(witness))
            answer=restore_prefix(trial['parent_prefix']);active_branch=None
            if ordinary_work is not None:
                ordinary_work['active']=None;ordinary_work['phase']='projection';ordinary_work['continuation_stage']=None
            return answer
        def ordinary_pending_state(row,context=None):
            # This is an actual invalid fixed-point witness, never a projected/valid parent.
            return dict(policy='unfinished_fixed_point_contact_repair/v1',context=ordinary_work['context']if context is None else context,
                q7=list(row['q7']),observation_id=row['observation_id'],physical_scene=row['physical_scene'],
                whole_state_accepted=False,validity_inherited=False,contact_status='ordinary_branch_budget_pending',
                initialization='unfinished_ordinary_branch_current_context',observation_source=observed_reference(row))
        def completed_point_stage(result):
            row=result.get('observation');contact=result.get('contact_guided_repair')or{}
            q=list(row['q7'])if row is not None else result['q'].tolist()
            error=result['position_error_m']
            if row is not None and q!=result['q'].tolist():
                accepted=next((step for step in reversed(contact.get('iterations')or[])
                    if step.get('checked_observation_id')==row['observation_id']and step['search_step_accepted']),None)
                error=None if accepted is None else accepted['projected_position_error_m']
            summary=(deepcopy(contact)if contact.get('resumed_completed_stage')else
                dict(status=contact.get('status'),iterations=[],source=provenance,
                    point_stage_evaluations=result['evaluations'],actual_contact_iteration_count=len(contact.get('iterations')or[]),
                    contact_revision_work=deepcopy(contact.get('contact_revision_work')),
                    last_completed_revision=deepcopy(contact.get('last_completed_revision')),
                    accepted_improvement=deepcopy(contact.get('accepted_improvement')),
                    actual_retained_observation=observed_reference(row)))
            return dict(context=deepcopy(search_context),basis_observation=deepcopy(row),
                failure_state=dict(q7=q,reason=result['reason'],position_error_m=error,
                    actual_observation=observed_reference(row),completed_contact_stage=summary))
        def begin_ordinary_episode(failed_traversal,result):
            nonlocal ordinary_work
            stage=completed_point_stage(result)
            ordinary_work=dict(stage,phase='projection',binding=deepcopy(branch_binding),
                failed_source_u=float(u[order[failed_traversal]]),parent_prefix=snapshot(),batches=[],pending_batch=None,active=None,
                continuation_stage=None,
                predecessor_source_u=float(u[entry if failed_traversal==entry+1 else order[failed_traversal-1]]),
                recipe=dict(amplitudes=[.10,.30],signs=[1.,-1.],least_squares_max_nfev=48,
                    minimum_normalized_displacement=.02,projection_trial_limit=96))
            if (point_predecessor_action is not None and point_predecessor_action['phase']=='done'
                    and point_predecessor_action['identity']['context']==search_context):
                # The identical hard point step already finished before LS/contact; do not repeat it as recovery.
                ordinary_work['predecessor_qp_action']=deepcopy(point_predecessor_action)
        def retain_completed_branch_stage(failed_traversal,result):
            nonlocal ordinary_work
            if result is None or failed_traversal<=0 or not backtrack_branches or validity_callback is None:return False
            contact=result.get('contact_guided_repair')or{}
            if (result.get('point_search_state')is not None or result['reason']=='search_budget_pending'
                    or contact.get('status')in('search_budget_pending','contact_diagnostic_budget_pending')):return False
            if active_branch is not None:
                ordinary_work['continuation_stage']=completed_point_stage(result)
            else:
                if ordinary_work is not None and ordinary_work['context']!=search_context:
                    metadata['ordinary_branch_context_not_reused']=dict(old_context=ordinary_work['context'],
                        current_context=search_context,reason='different_completed_mandatory_point',source=provenance)
                    ordinary_work=None
                if ordinary_work is None:begin_ordinary_episode(failed_traversal,result)
            row=result.get('observation')
            if row is not None and row['valid']is False:result['point_search_state']=ordinary_pending_state(row,search_context)
            metadata['ordinary_completed_stage_saved_at_pause']=True
            return True
        def pending_state(index,saved):
            if ordinary_work is None:return saved
            predecessor=states[entry]if traversal==entry+1 else previous
            if (ordinary_work['phase']=='projection'and ordinary_work['failed_source_u']==float(u[index])
                    and ordinary_work['context']['predecessor_q7']==predecessor.tolist()):
                row=ordinary_work['basis_observation'];ref=ordinary_work['failure_state']['actual_observation']
                if row is not None and row['valid']is False and ref['observation_file']==provenance['observation_file']:
                    return ordinary_pending_state(row)
            return saved if saved is not None and saved['context']['source_u']==float(u[index])and saved['context']['predecessor_q7']==predecessor.tolist()else None
        def rebind_ordinary_result(work):
            root=work['failure_state'];context=work['context'];q=np.asarray(root['q7'],float)
            if np.any(q<np.asarray(context['lower_q7']))or np.any(q>np.asarray(context['upper_q7'])):
                raise ValueError('Ordinary episode basis differs from its original point bounds')
            error=float(np.linalg.norm(arm.process_point(q)[0]-np.asarray(context['target_m'])))
            row=None
            if error<=.0005:
                if budget_available is not None and not budget_available():return None
                row=validity_callback(q)
                if row['physical_scene']!=point_search_context['physical_scene']:
                    raise ValueError('Ordinary episode observation has a different physical scene')
                work['basis_observation']=deepcopy(row);work['failure_state']['actual_observation']=observed_reference(row)
            work['failure_state']['position_error_m']=error
            return dict(reason='point_follow_position'if error>.0005 else None if row['valid']else'point_follow_body_or_self_clearance',
                q=q,position_error_m=error,evaluations=0,observation=row,node_observations=[]if row is None else[row['observation_id']],
                local_redundancy_repairs=[],point_search_state=None,
                contact_guided_repair=dict(root['completed_contact_stage'],resumed_completed_stage=True))
        speed=np.r_[self.rail_speed,self.velocity_limits]
        def free_entry_pending_state(observation):
            return dict(policy='unfinished_fixed_point_contact_repair/v1',context=search_context,
                q7=list(observation['q7']),observation_id=observation['observation_id'],
                physical_scene=observation['physical_scene'],whole_state_accepted=False,validity_inherited=False,
                contact_status='search_budget_pending',initialization='unfinished_free_entry_svd_current_context',
                entry_initialization_work=dict(free_entry_work))
        def finish_free_entry_work(reason,observation):
            nonlocal free_entry_work,free_entry_terminal
            if free_entry_work is not None:
                free_entry_terminal=dict(reason=reason,context=search_context,q7=list(observation['q7']),
                    observation_id=observation['observation_id'],physical_scene=observation['physical_scene'],
                    whole_state_accepted=False,entry_initialization_work=dict(free_entry_work))
            free_entry_work=None
        def solve_entry_initializations(resumed):
            nonlocal free_entry_work,branch_projections
            work=(resumed or{}).get('entry_initialization_work');trials=[];checked_ids=[];best=None;last=None;fallback=None
            release_index=(work or {}).get('release_index')
            def allowed():return budget_available is None or budget_available()
            def run(guess,saved,repair,kind,branch_index):
                result=self._solve_point_target(arm,target,reference_axis,previous,lo,hi,rails[index],
                    axis_soft_weight=axis_soft_weight,validity_callback=validity_callback,budget_available=budget_available,
                    repair_nullspace=repair and repair_nullspace,contact_constraints_callback=contact_constraints_callback,
                    saved_search_state=saved,search_context=search_context,initial_guess=guess,search_provenance=provenance)
                observation=result.get('observation');checked_ids.extend(result['node_observations'])
                trials.append(dict(kind=kind,branch_index=branch_index,
                    initial_guess_q7=None if guess is None else guess.tolist(),solver_result_q7=result['q'].tolist(),
                    reason=result['reason'],position_error_m=result['position_error_m'],
                    observation_id=None if observation is None else observation.get('observation_id'),
                    observation_valid=None if observation is None else observation.get('valid'),
                    checked_node_observation_ids=list(result['node_observations']),
                    raw_initial_guess=result.get('raw_initial_guess')))
                return result
            def finish(result):
                result['node_observations']=checked_ids
                metadata.setdefault('analytic_entry_initializations',[]).extend(trials)
                return result
            def gap(result):
                observation=result['observation']
                return min(observation['minimum_body_m'],observation['self_clearance_m'])
            def retain(result,phase):
                observation=result.get('observation')
                if (search_context is not None and observation is not None and observation.get('valid')is False
                        and observation.get('observation_id')is not None):
                    state=result.get('point_search_state')or dict(policy='unfinished_fixed_point_contact_repair/v1',
                        context=search_context,q7=list(observation['q7']),observation_id=observation['observation_id'],
                        physical_scene=observation['physical_scene'],whole_state_accepted=False,validity_inherited=False,
                        contact_status='search_budget_pending',initialization='observed_analytic_entry_screen_current_context')
                    if result.get('contact_guided_repair')is None:state['contact_stage_not_started']=True
                    state['entry_initialization_work']=dict(phase=phase,guesses_q7=guesses,next_index=cursor,
                                                            release_index=release_index)
                    result['point_search_state']=state
                return finish(result)
            if work is not None and work['phase']=='free_entry_svd':
                # Rebind the actual invalid basis without restarting contact repair.
                last=run(None,resumed,False,'reobserve_free_entry_svd_basis',work['next_index'])
                if last['reason']is None:return finish(last)
                free_entry_work=dict(work);branch_projections=work['projection_trials']
                return finish(last)
            if resumed is not None:
                contact_pending=(work is not None and work['phase']=='contact')or(work is None and
                    resumed.get('contact_status')in('search_budget_pending','contact_diagnostic_budget_pending'))
                last=run(None,resumed,contact_pending,'resume_contact'if contact_pending else'reobserve_screen_seed',
                    None if work is None else work['next_index'])
                if last['reason']is None:return finish(last)
                if last.get('observation')is not None:fallback=last
                if work is None and last.get('point_search_state')is not None:return finish(last)
                if work is not None:
                    guesses=work['guesses_q7'];cursor=work['next_index']
                    if last.get('point_search_state')is not None:return retain(last,work['phase'])
                    if work['phase']=='contact':return finish(last)
                    if last.get('observation')is not None:best=last
            def probe_transverse():
                for i,q0 in enumerate(transverse_entry_seeds(arm,target,lo,hi,allowed,lambda:obs)):
                    if not allowed():break
                    obs=validity_callback(q0)
                    checked_ids.append(obs.get('observation_id'))
                    error=float(np.linalg.norm(arm.process_point(q0)[0]-target))
                    trials.append(dict(kind='transverse_entry',branch_index=i,initial_guess_q7=q0.tolist(),
                        solver_result_q7=q0.tolist(),position_error_m=error,observation_id=obs.get('observation_id'),
                        observation_valid=bool(obs['valid']),checked_node_observation_ids=[obs.get('observation_id')],
                        reason=None if obs['valid'] else 'point_follow_body_or_self_clearance'))
                    if obs['valid']:
                        retain_transverse_prior(q0)
                        return finish(dict(reason=None,q=q0,position_error_m=error,evaluations=0,
                            observation=obs,local_redundancy_repairs=[],contact_guided_repair=None,point_search_state=None))
            fresh_probe=work is None and resumed is None and try_transverse_entry
            if fresh_probe and not transverse_after_screen:
                solution=probe_transverse()
                if solution is not None:return solution
            if work is None:
                models=(self.generator.forward(arm),self.generator.backward(arm))
                rotation=rotations[index];model_rotation=rotation@arm.mount[:3,:3].T
                phi=float(Rotation.from_matrix(model_rotation@models[0].alignment(reference_axis).as_matrix().T).as_rotvec()@reference_axis)
                model_choices=[model.solve(target,reference_axis,phi,[float(rails[index])])for model in models]
                choices=np.vstack(model_choices)
                branch_bounds=np.column_stack((lo,hi));weights=np.array([3.,1.,1.,1.,.5,.5,.5])
                ranked_groups=[]
                for group in model_choices:
                    representatives=[]
                    for raw in group:
                        nearest=self.generator.branch_ranker([raw],previous,branch_bounds,weights=weights,max_results=1)
                        if not len(nearest):continue
                        q=nearest[0]
                        if any(abs(q[0]-other[0])<=1e-10 and
                                np.max(np.abs((q[1:]-other[1:]+np.pi)%(2*np.pi)-np.pi))<=1e-10
                                for other in representatives):continue
                        representatives.append(q)
                    ranked_groups.append(list(self.generator.branch_ranker(representatives,previous,branch_bounds,
                        weights=weights,periodic_axes=(),max_results=self.beam_width)))
                # Alternate shoulder groups before filling spare slots with numerical turn initials.
                ranked=[]
                while len(ranked)<self.beam_width and any(ranked_groups):
                    for group in ranked_groups:
                        while group:
                            q=group.pop(0)
                            if any(abs(q[0]-other[0])<=1e-10 and
                                    np.max(np.abs((q[1:]-other[1:]+np.pi)%(2*np.pi)-np.pi))<=1e-10
                                    for other in ranked):continue
                            ranked.append(q);break
                        if len(ranked)>=self.beam_width:break
                if len(ranked)<self.beam_width:
                    turn_candidates=self.generator.branch_ranker(choices,previous,branch_bounds,
                        weights=weights,max_results=self.beam_width)
                    for q in turn_candidates:
                        if len(ranked)>=self.beam_width:break
                        if not any(np.max(np.abs(q-other))<=1e-10 for other in ranked):ranked.append(q)
                guesses=[q.tolist()for q in ranked]+[None];cursor=0
            while cursor<len(guesses)and allowed():
                guess=guesses[cursor]
                last=run(None if guess is None else np.asarray(guess),None,False,
                    'normal_ls'if guess is None else 'joint_limit_release' if cursor==release_index else
                    'target_facing' if cursor and guesses[cursor-1] is None else 'analytic_branch',cursor)
                observation=last.get('observation')
                if last['reason']is None:return finish(last)
                if last['reason']=='search_budget_pending':return retain(last,'screen')
                if (guess is None and best is None and last['reason']=='point_follow_position'
                        and cursor+1==len(guesses) and try_facing_seed):
                    facing=target_facing_seed(arm,target,previous,lo,hi)
                    if facing is not None:
                        guesses.append(facing.tolist())
                    released=release_shoulder_elbow(previous,last['q'],lo,hi)
                    if released is not None:
                        release_index=len(guesses)
                        guesses.append(released.tolist())
                if last['reason']!='point_follow_position'and(observation is None or observation.get('observation_id')is None):break
                cursor+=1
                if observation is not None and(best is None or gap(last)>gap(best)):best=last
            # A failed nominal screen can still leave an open lateral approach.
            # Try it before consuming the remaining budget on contact repair.
            if fresh_probe and transverse_after_screen and allowed() and last is not None:
                solution=probe_transverse()
                if solution is not None:return solution
            if not allowed():
                if best is not None:return retain(best,'screen'if cursor<len(guesses)else'contact')
                if fallback is not None:return retain(fallback,'screen')
                if last is not None:return retain(last,'screen')
                return finish(dict(reason='search_budget_pending',q=previous.copy(),position_error_m=None,
                    evaluations=0,observation=None,node_observations=[],local_redundancy_repairs=[],
                    contact_guided_repair=None,point_search_state=None))
            if best is None:best=fallback
            if best is not None:
                observation=best['observation']
                state=dict(policy='unfinished_fixed_point_contact_repair/v1',context=search_context,
                    q7=list(observation['q7']),observation_id=observation['observation_id'],
                    physical_scene=observation['physical_scene'],whole_state_accepted=False,validity_inherited=False,
                    initialization='observed_analytic_entry_screen_current_context',contact_stage_not_started=True)
                last=run(None,state,True,'contact_after_screen',cursor)
                if last.get('point_search_state')is not None:return retain(last,'contact')
            return finish(last)

        def try_predecessor_qp_action(failed_traversal):
            """One direct-target recovery action; parent SVD work and contact work stay intact."""
            nonlocal branch_projections,maximum_error
            if ordinary_work is None or active_branch is not None or failed_traversal<=0:return 'deferred',None
            action=ordinary_work.get('predecessor_qp_action')
            if action is not None and action['phase']=='done':return 'failed',None
            # Finish an already counted original SVD whole-state check first.
            if any(b['pending_projection']is not None for b in ordinary_work['batches']):return 'deferred',None
            if budget_available is not None and not budget_available():return 'pending',None
            context=ordinary_work['context'];index=order[failed_traversal]
            if context is None:return 'deferred',None
            prior_index=entry if failed_traversal==entry+1 else order[failed_traversal-1]
            parent=states[prior_index].copy();target=np.asarray(context['target_m'],float)
            if (float(u[index])!=ordinary_work['failed_source_u']or float(u[prior_index])!=ordinary_work['predecessor_source_u']
                    or parent.tolist()!=context['predecessor_q7']):
                raise ValueError('Predecessor QP action differs from the actual ordinary episode prefix')
            identity=dict(context=context,predecessor_source_u=float(u[prior_index]),predecessor_q7=parent.tolist())
            if action is None:
                if branch_projections>=96:return 'deferred',None
                branch_projections+=1
                action=dict(identity=deepcopy(identity),phase='feedback',source=provenance,
                    counted_projection_slot=branch_projections,hard_contact_constraints=True,
                    whole_state_accepted=False,phase_I=None,phase_I_source=None)
                ordinary_work['predecessor_qp_action']=action
            elif action['identity']!=identity:raise ValueError('Saved predecessor QP action has a different exact context')
            outcome,result=_solve_predecessor_hard_step(arm,action,context,parent,robot_id=robot_id,tool_id=tool_id,validity_callback=validity_callback,
                contact_constraints_callback=contact_constraints_callback,budget_available=budget_available,
                provenance=provenance,observed_reference=observed_reference,node_observations=node_observations)
            if outcome!='passed':return outcome,None
            q=result['q'];error=result['position_error_m'];checked=result['observation']
            states[index]=q;completed_indices[:]=order[:failed_traversal+1];maximum_error=max(maximum_error,error)
            branch_repairs.append(dict(kind='valid_predecessor_target_qp',status='failed_sample_geometry_passed',
                failed_source_u=float(u[index]),predecessor_source_u=float(u[prior_index]),predecessor_q7=parent.tolist(),
                accepted_observation=observed_reference(checked),replacement_q7=q.tolist(),
                cumulative_projection_trials=branch_projections,dense_recheck_required=True,source=provenance))
            finish_ordinary('failed_sample_whole_state_valid',checked)
            return 'passed',(failed_traversal+1,q)

        def restore_branch(failed_traversal,witness,*,free_entry=False,branch_feedback=None,failure_result=None):
            """Resume the original finite parent substitutions; only real failure rolls a trial back."""
            nonlocal branch_projections,active_branch,free_entry_work,ordinary_work
            if budget_available is not None and not budget_available():return None
            rolled_back_active=False
            if active_branch is not None:
                original_u=active_branch['failed_source_u'];original_witness=active_branch['witness']
                resumed_traversal,resumed_q=rollback_ordinary('actual_continuation_failure',witness if witness.get('q7')else None)
                failed_traversal=order.index(int(np.flatnonzero(u==original_u)[0]));witness=original_witness
                if resumed_traversal<failed_traversal:return resumed_traversal,resumed_q
                rolled_back_active=True
            if not backtrack_branches or validity_callback is None:return None
            failed_u=float(u[order[failed_traversal]])
            if not free_entry and failed_traversal>0:
                if (ordinary_work is not None and not rolled_back_active
                        and(ordinary_work['failed_source_u']!=failed_u or ordinary_work['context']!=search_context)):
                    metadata['ordinary_branch_context_not_reused']=dict(old_context=ordinary_work['context'],
                        current_context=search_context,reason='different_actual_mandatory_point_failure',source=provenance)
                    ordinary_work=None
                if ordinary_work is None:
                    if failure_result is None:raise ValueError('Ordinary branch must retain its actually completed point stage')
                    begin_ordinary_episode(failed_traversal,failure_result)
            projected_pending=bool(ordinary_work is not None and(any(b['pending_projection']is not None for b in ordinary_work['batches'])
                or(ordinary_work.get('predecessor_qp_action')is not None and ordinary_work['predecessor_qp_action']['phase']!='done')))
            if branch_projections>=96 and not projected_pending:
                if free_entry:finish_free_entry_work('projection_trial_limit_exhausted',witness)
                else:finish_ordinary('projection_trial_limit_exhausted',witness if witness.get('q7')else None)
                return None
            if failed_traversal==0 and not free_entry:return None
            can_reselect_entry=bool(global_entry_search and fixed_entry_q is None
                and failed_traversal>0 and witness.get('valid')is False)
            branch_start=entry+1 if failed_traversal>entry else 1
            free_state=_state(witness['q7'])if free_entry else None
            parent_key=(failed_u,tuple(np.round(free_state if free_entry else states[order[failed_traversal-1]],9)))
            if not free_entry and ordinary_work is not None:
                if any(ordinary_identity(t['ordinary_branch_work'])==ordinary_identity(ordinary_work)
                        and t['reason']in('finite_ordinary_batches_exhausted','projection_trial_limit_exhausted','failed_sample_whole_state_valid')
                        for t in closed_ordinary+ordinary_terminals):
                    ordinary_work=None;return None
                outcome,answer=try_predecessor_qp_action(failed_traversal)
                if outcome=='pending':return None
                if outcome=='passed':return answer
            def depth_count(lookback):
                position=failed_traversal-lookback
                return 0 if position<0 else branch_depth_trials.get((parent_key,float(u[order[position]])),0)
            lookbacks=((0,)if free_entry else sorted(set((1,2,4,8)+
                ((failed_traversal,)if can_reselect_entry else())),
                key=lambda k:(depth_count(k),k)))
            if ordinary_work is not None and ordinary_work['pending_batch']is not None:
                pending_batch=ordinary_work['batches'][ordinary_work['pending_batch']]
                parent_index=int(np.flatnonzero(u==pending_batch['parent_source_u'])[0])
                pending_lookback=failed_traversal-order.index(parent_index)
                if pending_lookback in lookbacks:lookbacks=[pending_lookback,*[k for k in lookbacks if k!=pending_lookback]]
            for lookback in lookbacks:
                position=failed_traversal-lookback
                reselect_entry=can_reselect_entry and position==0 and order[position]==entry
                if not free_entry and position<branch_start and not reselect_entry:continue
                index=order[position];old=free_state.copy()if free_entry else states[index].copy()
                delta=np.r_[.10,np.full(6,self.continuity)]
                predecessor=None
                if free_entry or reselect_entry:
                    lo=bounds[:,0].copy();hi=bounds[:,1].copy();delta=(hi-lo)*.5
                else:
                    predecessor=states[entry]if position==entry+1 else states[order[position-1]]
                    lo=np.maximum(bounds[:,0],predecessor-delta);hi=np.minimum(bounds[:,1],predecessor+delta)
                target=points[index];axis=rotations[index]@arm.spray_axis
                parent_context=dict(source_u=float(u[index]),parent_q7=old.tolist(),
                    predecessor_source_u=None if predecessor is None else float(u[entry if position==entry+1 else order[position-1]]),
                    predecessor_q7=None if predecessor is None else predecessor.tolist(),lower_q7=lo.tolist(),upper_q7=hi.tolist(),
                    target_m=target.tolist(),reference_axis_world=axis.tolist(),rail_reference_m=float(rails[index]),entry_reselected=reselect_entry)
                batch=None
                if ordinary_work is not None:
                    batch=next((b for b in ordinary_work['batches']if b['parent_context']==parent_context),None)
                if batch is not None:directions=np.asarray(batch['directions_q7'],float)
                elif free_entry and free_entry_work is not None:directions=np.asarray(free_entry_work['directions_q7'],float)
                else:
                    _,_,linear,_=_point_and_jacobian(arm,old)
                    _,_,vh=np.linalg.svd(linear*delta[None,:],full_matrices=True);directions=vh[3:]
                    if free_entry and not completed_indices and active_branch is None:
                        basis_source=dict(policy='current_tight_contact_TCP_nullspace_Householder',
                            status='complete_same_state_feedback_unavailable',geometry_acceptance_claimed=False)
                        if (branch_feedback is not None and branch_feedback['q7']==old.tolist()
                                and branch_feedback['observation_id']==witness['observation_id']
                                and branch_feedback['physical_scene']==witness['physical_scene']):
                            rows=[row for row in branch_feedback['linear_constraints']if row['activated_by_current_witness']]
                            if rows:
                                row=max(rows,key=lambda item:item['required_m']-item['gap_m'])
                                gradient=np.asarray(row['gradient'],float)
                                h=directions@(delta*gradient);length=float(np.linalg.norm(h))
                                basis_source.update(observation_id=witness['observation_id'],q7=old.tolist(),
                                    physical_scene=witness['physical_scene'],constraint=dict(row),
                                    diagnostic_references=[ref for ref in branch_feedback['diagnostic_references']if ref['q7']==old.tolist()],
                                    scaled_contact_null_projection_m=length,
                                    status='no_resolved_first_order_contact_retreat_direction')
                                if length>1e-12:
                                    unit=h/length;e0=np.zeros(len(unit));e0[0]=1.;v=e0-unit
                                    squared=float(v@v)
                                    if squared>1e-24:
                                        H=np.eye(len(unit))-2.*np.outer(v,v)/squared
                                        directions=H@directions
                                    basis_source.update(status='tight_contact_retreat_basis_aligned',
                                        first_positive_direction_gap_derivative_m=length,
                                        derivative_scope='unclipped_tangent_direction_before_original_LS_and_whole_gate')
                            else:basis_source['status']='no_current_penetration_constraint'
                        free_entry_work=dict(phase='free_entry_svd',directions_q7=directions.tolist(),
                            recipe=dict(amplitudes=[.10,.30],signs=[1.,-1.],least_squares_max_nfev=48,
                                minimum_normalized_displacement=.02),next_index=0,projection_trials=branch_projections,
                            basis_source=basis_source)
                if ordinary_work is not None:
                    if batch is None:
                        batch=dict(parent_context=parent_context,parent_source_u=float(u[index]),lookback=lookback,
                            directions_q7=directions.tolist(),seeds_q7=[np.clip(old+s*a*delta*d,lo+1e-10,hi-1e-10).tolist()
                                for a in(.10,.30)for d in directions for s in(1.,-1.)],
                            next_index=0,completed_trials=[],pending_projection=None,source=provenance)
                        ordinary_work['batches'].append(batch)
                    ordinary_work['pending_batch']=ordinary_work['batches'].index(batch)
                for amplitude_index,amplitude in enumerate((.10,.30)):
                    for direction_index,direction in enumerate(directions):
                        for sign_index,sign in enumerate((1.,-1.)):
                            projection_index=(amplitude_index*len(directions)+direction_index)*2+sign_index
                            if free_entry and projection_index<free_entry_work['next_index']:continue
                            if batch is not None and projection_index<batch['next_index']:continue
                            projected=None if batch is None else batch['pending_projection']
                            if branch_projections>=96 and projected is None:
                                if free_entry:finish_free_entry_work('projection_trial_limit_exhausted',witness)
                                else:finish_ordinary('projection_trial_limit_exhausted',witness if witness.get('q7')else None)
                                return None
                            if budget_available is not None and not budget_available():return None
                            if projected is None:
                                key=(float(u[index]),tuple(np.round(old,9)),amplitude,direction_index,sign)
                                if key in tried_branch_seeds:
                                    if batch is not None:
                                        batch['next_index']=projection_index+1
                                        batch['completed_trials'].append(dict(index=projection_index,
                                            reason='previously_tried_same_parent_reference',reference_key=[key[0],list(key[1]),*key[2:]],source=provenance))
                                    continue
                                tried_branch_seeds.add(key);branch_projections+=1
                                if free_entry:free_entry_work['projection_trials']=branch_projections
                                depth_key=(parent_key,float(u[index]))
                                branch_depth_trials[depth_key]=branch_depth_trials.get(depth_key,0)+1
                                reference=(np.asarray(batch['seeds_q7'][projection_index])if batch is not None else
                                    np.clip(old+sign*amplitude*delta*direction,lo+1e-10,hi-1e-10))
                                def residual(q):
                                    p,a,_,_=_point_and_jacobian(arm,q)
                                    return np.r_[p-target,axis_soft_weight*(a-axis),
                                        .00005*(q-reference)/speed,.0001*(q[0]-rails[index])]
                                def jacobian(q):
                                    _,_,linear,angular=_point_and_jacobian(arm,q)
                                    return np.vstack((linear,axis_soft_weight*angular,np.diag(.00005/speed),np.r_[.0001,np.zeros(6)]))
                                q=least_squares(residual,reference,jac=jacobian,bounds=(lo,hi),max_nfev=48,
                                    ftol=1e-9,xtol=1e-9,gtol=1e-9).x
                                error=float(np.linalg.norm(arm.process_point(q)[0]-target))
                                if error>.0005 or float(np.linalg.norm((q-old)/delta))<.02:
                                    if free_entry:free_entry_work['next_index']=projection_index+1
                                    if batch is not None:
                                        batch['next_index']=projection_index+1
                                        batch['completed_trials'].append(dict(index=projection_index,reason='position_or_displacement_gate',
                                            position_error_m=error,projected_q7=q.tolist(),source=provenance))
                                    continue
                                if batch is not None:batch['pending_projection']=dict(phase='whole_state_check',index=projection_index,
                                    q7=q.tolist(),position_error_m=error,whole_state_accepted=False,source=provenance)
                            else:q=np.asarray(projected['q7']);error=projected['position_error_m']
                            if budget_available is not None and not budget_available():return None
                            # A stored projection is only a candidate: recheck bounds and FK before its actual whole-state gate.
                            if projected is not None and (np.any(q<lo)or np.any(q>hi)
                                    or np.linalg.norm(arm.process_point(q)[0]-target)>.0005):
                                raise ValueError('Pending ordinary projection differs from its original parent subproblem')
                            observation=validity_callback(q);node_observations.append(observation.get('observation_id'))
                            if free_entry:free_entry_work['next_index']=projection_index+1
                            if batch is not None:
                                batch['pending_projection']=None;batch['next_index']=projection_index+1
                                batch['completed_trials'].append(dict(index=projection_index,observation=observed_reference(observation),position_error_m=error))
                            if not observation['valid']:
                                if not free_entry:
                                    outcome,answer=try_predecessor_qp_action(failed_traversal)
                                    if outcome=='pending':return None
                                    if outcome=='passed':return answer
                                continue
                            if free_entry:free_entry_work=None
                            if not free_entry:
                                active_branch=dict(parent_prefix=snapshot(),failed_source_u=failed_u,
                                    witness=dict(witness,observation_source=provenance),record_index=len(branch_repairs))
                                if ordinary_work is not None:ordinary_work['active']=deepcopy(active_branch);ordinary_work['phase']='continuation'
                            states[index]=q;completed_indices[:]=order[:position+1]
                            kept_progress={float(u[k])for k in order[:position]}
                            repairs[:]=[r for r in repairs if r['source_u']in kept_progress]
                            branch_repairs.append(dict(failed_source_u=failed_u,
                                status='unfixed_entry_geometry_passed'if free_entry else'provisional_until_failed_sample_passed',
                                restored_source_u=float(u[index]),lookback_nodes=lookback,
                                failed_observation_id=witness.get('observation_id'),accepted_observation_id=observation.get('observation_id'),
                                failed_observation=observed_reference(witness)if witness.get('q7')else None,
                                accepted_observation=observed_reference(observation),prior_q7=old.tolist(),replacement_q7=q.tolist(),
                                cumulative_projection_trials=branch_projections,
                                preserved_entry_q7=None if free_entry or reselect_entry else states[entry].tolist(),
                                entry_was_unfixed=free_entry or reselect_entry,previous_safe_prefix_retained=not(free_entry or reselect_entry),dense_recheck_required=True))
                            return position+1,q
                if batch is not None and batch['next_index']==len(batch['seeds_q7']):ordinary_work['pending_batch']=None
            if free_entry:finish_free_entry_work('all_16_projection_trials_completed',witness)
            else:finish_ordinary('finite_ordinary_batches_exhausted',witness if witness.get('q7')else None)
            return None
        traversal=0;saved_points={}
        if fixed_entry_q is not None:
            fixed=_state(fixed_entry_q)
            if (np.any(fixed<bounds[:,0])or np.any(fixed>bounds[:,1])or
                    np.linalg.norm(arm.process_point(fixed)[0]-points[entry])>.0005):
                raise ValueError('Gun-off entry endpoint does not meet this original curve entry')
            observation=validity_callback(fixed)if validity_callback is not None else None
            if observation is None or not observation['valid']:
                raise ValueError('Gun-off entry requires an actual valid endpoint observation')
            states[entry]=fixed;completed_indices.append(entry);previous=fixed.copy();traversal=1
            node_observations.append(observation['observation_id'])
            metadata.update(entry_endpoint_fixed_from_verified_gun_off_continuation=True)
            if saved_partial is not None:
                mapping=dict(zip(map(float,saved_partial['source_u']),saved_partial['q7']))
                if not np.array_equal(np.asarray(mapping.get(float(u[entry]),[])),fixed):
                    metadata['old_point_prefix_not_joined_reason']='different_exact_entry_endpoint'
                    saved_partial=None
                else:
                    completed_indices.clear();traversal=0;previous=fixed.copy()
        if projected_entry:
            from paper_contact_feedback import continue_contact_interval
            model=interval_model()
            def advance(done):
                if point_progress is not None:point_progress(done,len(u))
            result=continue_contact_interval(seed_q,zip(u,points),bounds=bounds,
                motion_scale=np.r_[.12,np.full(len(bounds)-1,.45)],model_radius=model['model_radius'],
                point_at=lambda q:arm.process_point(q)[0],gap_at=model['model_value'],observe=validity_callback,
                diagnose=lambda w:contact_constraints_callback(w,bounds).get('models',[]),
                budget_available=budget_available or (lambda:True),position_tol_m=.0005,
                planning_gap_m=.0016,on_progress=advance)
            nodes=result['nodes']
            metadata['projected_entry_follow']=dict(status=result['status'],node_count=len(nodes),
                corrections=sum(n['corrections'] for n in nodes),dense_verification_required=True)
            if nodes:
                saved_partial=dict(q7=[n['q'] for n in nodes],source_u=[n['source_u'] for n in nodes],
                                   entry_source_u=0.)
        rebound_rows=[]
        if saved_partial is not None:
            # The upstream handoff binds the exact task, physical scene and choice.
            # Re-observe every reused point through the current exact-state cache;
            # a cache miss is a real query under the same budget.
            saved_states=np.asarray(saved_partial['q7'],float)
            saved_progress=np.asarray(saved_partial['source_u'],float)
            if (saved_states.shape!=(len(saved_progress),7)or not np.isfinite(saved_states).all()
                    or not np.isfinite(saved_progress).all()or np.any(np.diff(saved_progress)<=0)
                    or float(saved_partial['entry_source_u'])!=float(u[entry])):
                raise ValueError('Saved point prefix differs from the current entry or samples')
            saved_points={float(value):state for value,state in zip(saved_progress,saved_states)}
            for position,index in enumerate(order):
                q=saved_points.get(float(u[index]))
                # A new mandatory sample breaks the reusable prefix. Continue IK
                # from that point; never jump across the new sampling requirement.
                if float(u[index])in recompute or q is None or validity_callback is None:break
                if budget_available is not None and not budget_available():break
                if np.any(q<bounds[:,0])or np.any(q>bounds[:,1]):break
                error=float(np.linalg.norm(arm.process_point(q)[0]-points[index]))
                if error>.0005:break
                if position:
                    prior_index=entry if position==entry+1 else order[position-1]
                    delta=np.abs(q-states[prior_index])
                    if delta[0]>.10+1e-12 or np.any(delta[1:]>self.continuity+1e-12):break
                observation=validity_callback(q)
                node_observations.append(observation.get('observation_id'))
                if not observation['valid']:break
                rebound_rows.append(observation)
                states[index]=q;completed_indices.append(index)
                maximum_error=max(maximum_error,error);traversal=position+1
            if traversal:previous=states[order[traversal-1]].copy()
            metadata.update(saved_partial_node_count=len(saved_progress),resumed_point_prefix_node_count=traversal,
                saved_point_prefix_reobserved_in_current_scene=bool(traversal),
                saved_segment_acceptance_inherited=False,full_dense_verification_still_required=True)
            if point_predecessor_action is not None and budget_available is not None and not budget_available():
                retained=dict(saved_partial,point_predecessor_qp_action=deepcopy(point_predecessor_action))
                metadata['saved_point_prefix_rebind_budget_pending']=True
                return _route(dict(base,status='search_pending',failure=dict(reason='search_budget_pending',
                    source_u=point_predecessor_action['identity']['context']['source_u'],partial_point_follow=retained,
                    branch_backtracking=branch_repairs,point_search_state=None)))
        ordinary_root_observation=None
        if ordinary_work is not None:
            # Rebind both the retained trial prefix (above) and the original rollback parent.
            # No old "valid" flag authorizes a substitution or final process edge.
            interrupted=False
            prefix=ordinary_work['parent_prefix'];refs=[]
            for value,q_row in zip(prefix['source_u'],prefix['q7']):
                if budget_available is not None and not budget_available():interrupted=True;break
                j=int(np.flatnonzero(u==value)[0]);q_row=np.asarray(q_row,float)
                if (np.any(q_row<bounds[:,0])or np.any(q_row>bounds[:,1])
                        or np.linalg.norm(arm.process_point(q_row)[0]-points[j])>.0005):
                    raise ValueError('Ordinary rollback parent differs from the current original curve/domain')
                rebound=validity_callback(q_row);node_observations.append(rebound['observation_id'])
                if not rebound['valid']or rebound['physical_scene']!=point_search_context['physical_scene']:
                    raise ValueError('Ordinary rollback parent did not pass the current physical state gate')
                refs.append(observed_reference(rebound))
            prefix['current_rebound_observations']=refs
            if not interrupted:
                rebound=rebind_ordinary_result(ordinary_work)
                if rebound is None:interrupted=True
                else:
                    ordinary_root_observation=rebound['observation'];root_error=rebound['position_error_m']
                    node_observations.extend(rebound['node_observations'])
            if interrupted:
                # Preserve the actually checked historical trial prefix while a current rebind is incomplete.
                retained=deepcopy(saved_partial);synchronize_work()
                retained['ordinary_branch_work']=deepcopy(ordinary_work);retained['branch_search_progress']=progress()
                metadata['ordinary_branch_rebind_pending']=True
                return _route(dict(base,status='search_pending',failure=dict(reason='search_budget_pending',
                    source_u=float(u[order[traversal]])if traversal<len(order)else ordinary_work['failed_source_u'],
                    partial_point_follow=retained,branch_backtracking=branch_repairs,point_search_state=saved_search_state)))
            if ordinary_work['active']is not None:
                active_branch=deepcopy(ordinary_work['active'])
                active_branch['witness']=(dict(ordinary_root_observation,observation_source=provenance)if ordinary_root_observation is not None
                    else dict(reason='point_follow_position',position_error_m=root_error))
            metadata.update(ordinary_branch_episode_rebound=True,
                resumed_ordinary_failed_source_u=ordinary_work['failed_source_u'],
                resumed_ordinary_projection_trials=branch_projections,
                resumed_ordinary_phase=ordinary_work['phase'])
        def interval_origin():
            if not 0<traversal<len(order):return None
            previous_index=entry if traversal==entry+1 else order[traversal-1]
            return dict(next_u=float(u[order[traversal]]),previous_q=states[previous_index].tolist())
        # Preserve the entry and any completed reverse leg. A suspended local
        # correction remains resumable unless the entire tail is recovered.
        terminal=None
        if (saved_partial and ordinary_work is None and active_branch is None and repair_nullspace
                and not recompute and len(rebound_rows)==traversal==len(saved_partial['source_u'])
                and 3<=traversal<len(order) and terminal_stall!=interval_origin()
                and (entry==len(order)-1 or traversal>=entry+3)
                and (budget_available is None or budget_available())):
            offset=0 if entry==len(order)-1 else entry
            leg=order if offset==0 else [entry,*order[entry+1:]]
            terminal_stall=interval_origin()
            terminal=terminal_follow(arm,leg,traversal-offset,points,states,bounds,self.continuity,
                                     validity_callback,budget_available)
            if terminal is not None:
                terminal['anchor_index']=leg[terminal['anchor']]
                for name in ('anchor','onset','stop'):terminal[name]+=offset
        if (terminal is None and interval_model is not None and saved_partial and ordinary_work is None and active_branch is None
                and repair_nullspace and not recompute and traversal==len(saved_partial['source_u'])
                and 0<traversal<len(order) and contact_constraints_callback is not None
                and interval_stall!=interval_origin() and (budget_available is None or budget_available())
                and (point_predecessor_action is None or point_predecessor_action['phase']=='done')
                and saved_progress[-1]-saved_progress[0]>=2./3.):
            from paper_contact_feedback import extend_rebound_frontier
            recovered,reports=extend_rebound_frontier(arm,curve,u,points,order,entry,traversal,states,
                bounds=bounds,continuity=self.continuity,model=interval_model(),
                observe=validity_callback,contacts=contact_constraints_callback,
                budget_available=budget_available or (lambda:True))
            metadata['interval_recovery']=dict(steps=reports,added_nodes=len(recovered),
                dense_verification_required=True)
            # Let ordinary predecessor search have the next budget if the
            # interval attempt could not advance even one structural node.
            interval_stall=None if recovered else interval_origin()
            for index,q,error,observation_id in recovered:
                states[index]=q;completed_indices.append(index);previous=q;traversal+=1
                node_observations.append(observation_id);maximum_error=max(maximum_error,error)
                if point_progress is not None:point_progress(traversal,len(u))
            if recovered:
                if point_predecessor_action is not None:
                    metadata['point_predecessor_qp_actions'].append(metadata.pop('point_predecessor_qp_action'))
                    point_predecessor_action=None
                saved_search_state=None;observed_failure_seed=None
        if terminal is not None or (saved_partial is not None and ordinary_work is None
                and (point_predecessor_action is None or point_predecessor_action['phase']=='done')
                and repair_nullspace and not recompute and traversal==len(saved_partial['source_u'])):
            relief=terminal or relieved_follow(arm,order,traversal,entry,points,states,rebound_rows,bounds,
                                    self.continuity,validity_callback,budget_available)
            if relief is not None:
                start=relief['anchor']+1;stop=relief['stop']
                states[order[start:stop]]=relief['nodes']
                metadata.update(resumed_point_prefix_node_count=start,
                    recomputed_saved_source_u=[float(u[i])for i in order[start:traversal]],
                    relieved_follow=dict(link=relief['link'],onset_u=float(u[order[relief['onset']]]),
                        anchor_u=float(u[relief.get('anchor_index',order[start-1])]),rechecked_nodes=len(relief['nodes']),
                        complete_segment_verification_required=True))
                if relief.get('method')=='terminal_nullspace':
                    metadata['relieved_follow'].update(method=relief['method'],offset=relief['offset'])
                completed_indices[:]=order[:stop]
                node_observations.extend(relief['ids'])
                traversal=stop;previous=states[order[stop-1]].copy()
                if point_predecessor_action is not None:
                    metadata['point_predecessor_qp_actions'].append(metadata.pop('point_predecessor_qp_action'))
                    point_predecessor_action=None
                saved_search_state=None;observed_failure_seed=None
        while traversal<len(order):
            index=order[traversal]
            if budget_available is not None and not budget_available():
                return _route(dict(base,status='search_pending',failure=dict(reason='search_budget_pending',source_u=float(u[index]),
                    partial_point_follow=partial_nodes(),branch_backtracking=branch_repairs,
                    point_search_state=pending_state(index,saved_search_state))))
            if traversal==entry+1:previous=states[entry].copy()
            target=points[index];reference_axis=rotations[index]@arm.spray_axis
            # References guide the redundant solution without fixing R or E1.
            delta=np.r_[.25 if traversal==0 else .10,np.full(6,.50 if traversal==0 else self.continuity)]
            lo=np.maximum(bounds[:,0],previous-delta);hi=np.minimum(bounds[:,1],previous+delta)
            if traversal==0 and global_entry_search:
                lo=bounds[:,0].copy();hi=bounds[:,1].copy()
                delta=(hi-lo)*.5
            guess=np.clip(previous,lo+1e-10,hi-1e-10)
            regularizer_reference=previous.copy()
            result=None;saved_node=None if float(u[index])in recompute else saved_points.get(float(u[index]))
            if (saved_node is not None and active_branch is None and validity_callback is not None
                    and np.all(saved_node>=lo)and np.all(saved_node<=hi)):
                saved_error=float(np.linalg.norm(arm.process_point(saved_node)[0]-target))
                if saved_error<=.0005:
                    checked=validity_callback(saved_node)
                    node_observations.append(checked.get('observation_id'))
                    if checked['valid']:
                        result=dict(reason=None,q=saved_node.copy(),position_error_m=saved_error,
                            observation=checked,node_observations=[],local_redundancy_repairs=[])
                        metadata.setdefault('revalidated_saved_suffix_source_u',[]).append(float(u[index]))
            if result is None and budget_available is not None and not budget_available():
                return _route(dict(base,status='search_pending',failure=dict(reason='search_budget_pending',source_u=float(u[index]),
                    partial_point_follow=partial_nodes(),branch_backtracking=branch_repairs,
                    point_search_state=pending_state(index,saved_search_state))))
            # The predecessor stays a verified node. A separate invalid q may
            # continue only this exact point/choice within its original bounds.
            search_context=(dict(point_search_context,task_id=task_id,robot_id=robot_id,tool_id=tool_id,
                source_reference_revision=curve.reference_revision,source_u=float(u[index]),
                predecessor_q7=previous.tolist(),target_m=target.tolist(),lower_q7=lo.tolist(),upper_q7=hi.tolist(),
                reference_axis_world=reference_axis.tolist(),rail_reference_m=float(rails[index]),
                axis_soft_weight=float(axis_soft_weight))if point_search_context is not None else None)
            closed_episode=None
            if result is None and ordinary_work is None and active_branch is None:
                prefix=snapshot()
                closed_episode=next((t for t in closed_ordinary if t['reason']in(
                    'finite_ordinary_batches_exhausted','projection_trial_limit_exhausted')
                    and t['ordinary_branch_work']['binding']==branch_binding
                    and t['ordinary_branch_work']['context']==search_context
                    and t['ordinary_branch_work']['parent_prefix']['source_u']==prefix['source_u']
                    and t['ordinary_branch_work']['parent_prefix']['q7']==prefix['q7']),None)
                if closed_episode is not None:
                    result=rebind_ordinary_result(deepcopy(closed_episode['ordinary_branch_work']))
                    if result is None:
                        return _route(dict(base,status='search_pending',failure=dict(reason='search_budget_pending',
                            source_u=float(u[index]),partial_point_follow=partial_nodes(),branch_backtracking=branch_repairs,
                            point_search_state=pending_state(index,saved_search_state))))
                    metadata['ordinary_finite_episode_already_closed']=closed_episode['history_source']
            resumed_search=(saved_search_state if result is None and saved_search_state is not None
                and saved_search_state.get('context')==search_context else None)
            if (result is None and resumed_search is None and observed_failure_seed is not None
                    and not(ordinary_work is not None and ordinary_work['phase']=='projection'
                        and ordinary_work['failed_source_u']==float(u[index])and ordinary_work['context']==search_context)
                    and observed_failure_seed['source_u']==float(u[index])and search_context is not None):
                old_observation=observed_failure_seed['observation']
                if (old_observation.get('valid')is not False
                        or old_observation.get('robot_id')!=robot_id
                        or old_observation.get('tool_symbol')!=tool_id
                        or old_observation.get('physical_scene')!=search_context['physical_scene']):
                    raise ValueError('Observed failed-point seed is not from this same physical execution mode')
                # Only the invalid q is an initial search proposal. The target,
                # safe predecessor and bounds here are CURRENT, not fabricated
                # fields of the historical failure. _solve rechecks FK and the
                # current whole-state observation before doing any contact step.
                failed_seed=np.asarray(old_observation['q7'],float)
                rejection=None
                if failed_seed.shape!=(7,)or not np.isfinite(failed_seed).all():
                    rejection='nonfinite_or_malformed_failed_point_seed'
                elif np.any(failed_seed<lo)or np.any(failed_seed>hi):
                    rejection='outside_current_safe_predecessor_bounds'
                elif np.linalg.norm(arm.process_point(failed_seed)[0]-target)>.0005:
                    rejection='different_current_virtual_TCP_target'
                metadata['observed_point_search_seed_admission']=dict(source_u=float(u[index]),
                    admitted_as_search_seed=rejection is None,rejection_reason=rejection,
                    source=observed_failure_seed['source'],whole_state_accepted=False)
                if rejection is None:
                    resumed_search=dict(policy='unfinished_fixed_point_contact_repair/v1',context=search_context,
                        q7=failed_seed.tolist(),observation_id=old_observation.get('observation_id'),
                        physical_scene=old_observation['physical_scene'],whole_state_accepted=False,
                        initialization='admitted_observed_failure_seed_current_context',
                        warm_seed_source=observed_failure_seed['source'])
                    contact_work=observed_failure_seed.get('contact_revision_work')
                    if contact_work is not None:
                        _bind_observed_contact(resumed_search,contact_work)
                    elif observed_failure_seed['source'].get('role')=='actual_joint_edge_sample_as_point_search_initial_only':
                        source=observed_failure_seed['source'];edge=source['joint_edge']
                        if (edge['profile_id']!=search_context['profile_id']or edge['physical_scene']!=search_context['physical_scene']
                                or edge['robot_id']!=robot_id or edge['tool_symbol']!=tool_id
                                or not 0.<edge['alpha']<1. or not edge['source_u'][0]<=source['actual_dense_source_u']<=edge['source_u'][1]):
                            raise ValueError('Dense search initial state differs from its actual failed edge')
                        resumed_search.update(contact_stage_not_started=True,new_contact_stage_source=source)
            if resumed_search is not None:
                metadata.update(resumed_point_search_source_u=float(u[index]),
                    resumed_point_search_observation_id=resumed_search.get('observation_id'),
                    invalid_search_q_not_inherited_as_safe_node=True,
                    point_search_initialization=resumed_search.get('initialization'))
            resuming_ordinary=bool(ordinary_work is not None and active_branch is None
                and ordinary_work['phase']=='projection'and ordinary_work['failed_source_u']==float(u[index]))
            if resuming_ordinary and ordinary_work['context']!=search_context:
                # A real new mandatory predecessor is a different subproblem; never relabel an old cursor.
                metadata['ordinary_branch_context_not_reused']=dict(source=provenance,
                    old_context=ordinary_work['context'],current_context=search_context,
                    reason='current_mandatory_predecessor_or_point_context_changed')
                ordinary_work=None;resuming_ordinary=False
            continuation=(ordinary_work or{}).get('continuation_stage')
            continuing_ordinary=bool(active_branch is not None and continuation is not None and continuation['context']==search_context)
            if (continuation is not None and continuation['context']['source_u']==float(u[index])
                    and continuation['context']!=search_context):
                metadata['ordinary_continuation_stage_not_reused']=dict(old_context=continuation['context'],current_context=search_context)
                ordinary_work['continuation_stage']=None
            if result is None and(resuming_ordinary or continuing_ordinary):
                result=rebind_ordinary_result(ordinary_work if resuming_ordinary else continuation)
                if result is None:
                    return _route(dict(base,status='search_pending',failure=dict(reason='search_budget_pending',
                        source_u=float(u[index]),partial_point_follow=partial_nodes(),branch_backtracking=branch_repairs,
                        point_search_state=pending_state(index,saved_search_state))))
                metadata['ordinary_completed_point_stage_rebound_without_LS_or_contact']=True
            if (entry_direction and result is None and traversal>0 and fixed_entry_q is not None
                    and closed_episode is None and active_branch is None and ordinary_work is None
                    and point_predecessor_action is None and resumed_search is None
                    and validity_callback is not None and (budget_available is None or budget_available())):
                # Carry the verified approach's local separating direction across the
                # glue-on boundary. Never carry over a feasibility result.
                hint=tangent_entry_seed(arm,previous,target,lo,hi,entry_direction,
                                        np.r_[self.rail_speed,self.velocity_limits])
                if hint is not None:
                    observation=validity_callback(hint)
                    step=metadata.setdefault('process_tangent_search',dict(proposed=0,point_passed=0))
                    step['proposed']+=1
                    if observation['valid']:
                        step['point_passed']+=1
                        result=dict(q=hint,position_error_m=float(np.linalg.norm(arm.process_point(hint)[0]-target)),
                            observation=observation,node_observations=[observation['observation_id']],
                            local_redundancy_repairs=[],reason=None,contact_guided_repair=None,point_search_state=None)
                    else:
                        node_observations.append(observation['observation_id'])
                        entry_direction=None
            if (result is None and closed_episode is None and not(resuming_ordinary or continuing_ordinary)
                    and traversal>0 and search_context is not None and repair_nullspace
                    and validity_callback is not None and contact_constraints_callback is not None):
                prior_index=entry if traversal==entry+1 else order[traversal-1]
                parent=states[prior_index].copy()
                identity=dict(binding=branch_binding,context=search_context,predecessor_source_u=float(u[prior_index]),predecessor_q7=parent.tolist())
                if point_predecessor_action is not None and point_predecessor_action['identity']!=identity:
                    metadata['point_predecessor_action_not_reused']=dict(previous_identity=point_predecessor_action['identity'],
                        current_identity=identity,reason='different_actual_point_or_predecessor')
                    point_predecessor_action=None
                if resumed_search is None and point_predecessor_action is not None:
                    resumed_search=deepcopy(point_predecessor_action['fallback_search_state'])
                stalled_edge_source=(resumed_search or{}).get('warm_seed_source')or{}
                stalled_edge_contact_priority=bool(resumed_search is not None
                    and resumed_search.get('context')==search_context
                    and stalled_edge_source.get('role')=='actual_joint_edge_sample_as_point_search_initial_only'
                    and stalled_edge_source.get('joint_edge',{}).get('source_progress_stalled')is True)
                if not stalled_edge_contact_priority:
                    if point_predecessor_action is None:
                        point_predecessor_action=dict(identity=deepcopy(identity),phase='feedback',source=provenance,
                            scope='normal_point_solve',hard_contact_constraints=True,whole_state_accepted=False,
                            phase_I=None,phase_I_source=None,fallback_search_state=deepcopy(resumed_search),
                            fallback_search_source=(deepcopy(observed_failure_seed['source'])
                                if observed_failure_seed is not None and resumed_search is not None else None))
                    if point_predecessor_action['phase']!='done':
                        outcome,predicted=_solve_predecessor_hard_step(arm,point_predecessor_action,search_context,parent,
                            robot_id=robot_id,tool_id=tool_id,validity_callback=validity_callback,contact_constraints_callback=contact_constraints_callback,
                            budget_available=budget_available,provenance=provenance,observed_reference=observed_reference,
                            node_observations=node_observations)
                        if outcome=='pending':
                            metadata['point_predecessor_qp_action']=deepcopy(point_predecessor_action)
                            # The old invalid search is preserved with its original source, not relabelled as a current observation.
                            return _route(dict(base,status='search_pending',failure=dict(reason='search_budget_pending',
                                source_u=float(u[index]),partial_point_follow=partial_nodes(),branch_backtracking=branch_repairs,
                                branch_backtracking_projection_trials=branch_projections,point_search_state=None)))
                        if outcome=='passed':
                            result=predicted
                            if resumed_search is not None:
                                point_predecessor_action['superseded_search_stage']=dict(
                                    state=deepcopy(resumed_search),source=point_predecessor_action['fallback_search_source'],
                                    reason='replaced_by_actual_whole_valid_target',contact_revisions_not_claimed_completed=True)
                        metadata['point_predecessor_qp_actions'].append(deepcopy(point_predecessor_action))
                    metadata['point_predecessor_qp_action']=deepcopy(point_predecessor_action)
            if result is None:
                if (traversal==0 and global_entry_search and fixed_entry_q is None
                        and validity_callback is not None and search_context is not None):
                    result=solve_entry_initializations(resumed_search)
                else:
                    result=self._solve_point_target(arm,target,reference_axis,previous,lo,hi,rails[index],
                        axis_soft_weight=axis_soft_weight,validity_callback=validity_callback,
                        budget_available=budget_available,repair_nullspace=repair_nullspace,
                        contact_constraints_callback=contact_constraints_callback,
                        saved_search_state=resumed_search,search_context=search_context,search_provenance=provenance)
            if (saved_search_state is not None
                    and saved_search_state.get('context',{}).get('source_u')==float(u[index])):
                saved_search_state=None
            if observed_failure_seed is not None and observed_failure_seed['source_u']==float(u[index]):
                observed_failure_seed=None
            q=result['q'];error=result['position_error_m'];observation=result.get('observation')
            node_observations.extend(result['node_observations'])
            repairs.extend(dict(item,source_u=float(u[index]))for item in result['local_redundancy_repairs'])
            if result['reason'] is not None:
                witness=(dict(reason='point_follow_position',position_error_m=error)
                    if result['reason']=='point_follow_position'else observation)
                contact=result.get('contact_guided_repair')or{};iterations=contact.get('iterations')or[]
                free_entry=bool(global_entry_search and fixed_entry_q is None and traversal==0
                    and result['reason']=='point_follow_body_or_self_clearance'
                    and observation is not None and observation.get('valid')is False
                    and not completed_indices and active_branch is None
                    and (free_entry_work is not None or contact.get('status')=='nonlinear_contact_step_unsolved'
                        or(contact.get('status')=='contact_point_linearization_infeasible'
                        and((iterations and iterations[-1].get('phase_I',{}).get('status')==2)
                            or(contact.get('last_completed_revision')is not None
                                and contact['last_completed_revision']['hard_phase_I_status']==2
                                and not contact['last_completed_revision']['search_step_accepted'])))
                        or(contact.get('status')=='finite_contact_revisions_exhausted'
                            and contact['retained_search_observation_id']==observation['observation_id']
                            and(any(step['search_step_accepted']and step['candidate_limiting_pair_merit_complete']
                                and step['candidate_limiting_pair_violation_m']<step['reference_limiting_pair_violation_m']
                                for step in iterations)or contact.get('accepted_improvement')is not None))))
                repair_pending=bool(result.get('point_search_state')is not None
                    or contact.get('status')in('search_budget_pending','contact_diagnostic_budget_pending')
                    or(budget_available is not None and not budget_available()))
                point_refinement=None
                if (closed_episode is None and not repair_pending and traversal>1 and len(completed_indices)>=2
                        and result['reason']=='point_follow_body_or_self_clearance'
                        and observation is not None and observation.get('valid')is False
                        and contact.get('status')in('contact_point_linearization_infeasible',
                            'finite_contact_revisions_exhausted','contact_point_projection_stalled','nonlinear_contact_step_unsolved')):
                    prior_index=entry if traversal==entry+1 else order[traversal-1]
                    prior_u=float(u[prior_index]);failed_u=float(u[index]);midpoint=(prior_u+failed_u)/2.
                    if min(prior_u,failed_u)<midpoint<max(prior_u,failed_u)and not np.any(u==midpoint):
                        mid_target=curve.eval(midpoint)
                        half_step=float(min(np.linalg.norm(mid_target-points[prior_index]),
                            np.linalg.norm(points[index]-mid_target)))
                        if half_step>.0005:
                            point_refinement=dict(source_u=midpoint,predecessor_source_u=prior_u,
                                failed_source_u=failed_u,minimum_half_step_m=half_step,
                                contact_status=contact['status'])
                if point_refinement is not None and active_branch is not None:
                    rollback_ordinary('actual_geometric_failure_before_mandatory_refinement',observation)
                restored=(None if closed_episode is not None or repair_pending or point_refinement is not None else
                    restore_branch(traversal,witness,free_entry=free_entry,
                        branch_feedback=result.get('retained_branch_feedback'),failure_result=result))
                if restored is not None:
                    traversal,previous=restored;continue
                ordinary_action_waiting=bool(ordinary_work is not None and ordinary_work['phase']=='projection'
                    and(ordinary_work.get('predecessor_qp_action')or{}).get('phase')in('feedback','solve','whole_state_check'))
                if (ordinary_work is not None and ordinary_work['phase']=='projection'
                        and(ordinary_action_waiting or(budget_available is not None and not budget_available()))):
                    index=int(np.flatnonzero(u==ordinary_work['failed_source_u'])[0]);search_context=ordinary_work['context']
                    root=ordinary_work['failure_state'];observation=ordinary_work['basis_observation'];error=root['position_error_m']
                    result=dict(reason=root['reason'],q=np.asarray(root['q7'],float),position_error_m=error,
                        evaluations=(root['completed_contact_stage']['point_stage_evaluations']
                            if root['completed_contact_stage']['source']==provenance else 0),
                        observation=observation,node_observations=[],local_redundancy_repairs=[],
                        contact_guided_repair=dict(root['completed_contact_stage'],resumed_completed_stage=True),
                        point_search_state=(ordinary_pending_state(observation)if observation is not None and observation['valid']is False else None))
                if (free_entry and free_entry_work is not None
                        and budget_available is not None and not budget_available()):
                    result['point_search_state']=free_entry_pending_state(observation)
                pending=repair_pending or ordinary_action_waiting or(budget_available is not None and not budget_available())
                if pending and closed_episode is None and point_refinement is None:retain_completed_branch_stage(traversal,result)
                failure=dict(reason='search_budget_pending'if pending else result['reason'],
                    source_u=float(u[index]),partial_point_follow=partial_nodes(),branch_backtracking=branch_repairs,
                    branch_backtracking_projection_trials=branch_projections)
                if point_refinement is not None:failure['point_refinement']=point_refinement
                if closed_episode is not None:failure['ordinary_finite_episode_already_closed']=closed_episode['history_source']
                if free_entry_terminal is not None:failure['free_entry_svd_terminal']=free_entry_terminal
                if result['reason']=='point_follow_position':
                    failure.update(position_error_m=error,evaluations=result['evaluations'])
                else:
                    failure.update(point_index=index,observation=observation,checked_node_observations=node_observations,
                        local_redundancy_repairs=repairs,contact_guided_repair=result['contact_guided_repair'],
                        point_search_state=result['point_search_state'])
                if metadata.get('analytic_entry_initializations'):
                    failure['analytic_entry_initializations']=metadata['analytic_entry_initializations']
                return _route(dict(base,status='search_pending'if pending else
                    'kinematic_failure'if result['reason']=='point_follow_position'else'geometry_guided_failure',failure=failure))
            if ordinary_work is not None and continuing_ordinary:ordinary_work['continuation_stage']=None
            if float(u[index])in recompute:
                metadata.setdefault('recomputed_saved_source_u',[]).append(float(u[index]))
            states[index]=q;completed_indices.append(index);previous=q;maximum_error=max(maximum_error,error)
            if point_progress is not None:
                point_progress(len(completed_indices),len(u))
            if (ordinary_work is not None and active_branch is None
                    and float(u[index])==ordinary_work['failed_source_u']):
                finish_ordinary('failed_sample_whole_state_valid',observation)
            if active_branch is not None and float(u[index])==active_branch['failed_source_u']:
                branch_repairs[active_branch['record_index']].update(status='continued_through_failed_sample',
                    continuation_passed_source_u=float(u[index]),
                    continuation_passed_observation=observed_reference(observation))
                active_branch=None
                finish_ordinary('failed_sample_whole_state_valid',observation)
            traversal+=1
        radii=_tcp_axis_radii(arm);d=np.abs(np.diff(states,axis=0))
        point_bound=np.maximum(np.diff(sample['arc_length_m']),d[:,0]+d[:,1:]@radii)
        durations=1.05*np.maximum.reduce((np.full(len(d),.001),point_bound/self.process_speed,
            d[:,0]/self.rail_speed,np.max(d[:,1:]/self.velocity_limits,axis=1)))
        maximum_error=max(maximum_error,max(float(np.linalg.norm(arm.process_point(q)[0]-target))
            for q,target in zip(states,points)))
        metadata.update(maximum_native_position_error_m=maximum_error,
            node_observation_ids=node_observations,local_redundancy_repairs=repairs,
            local_redundancy_repair_enabled=repair_nullspace,
            branch_backtracking_enabled=backtrack_branches,branch_backtracking=branch_repairs,
            branch_backtracking_projection_trials=branch_projections,
            time_parameterisation='piecewise_joint_linear_with_5percent_speed_margin',
            process_tcp_speed_limit_m_s=self.process_speed,rail_speed_limit_m_s=self.rail_speed,
            joint_speed_limits_rad_s=self.velocity_limits.tolist(),serial_axis_radii_m=radii.tolist())
        return _route(dict(base,q=tuple(tuple(map(float,row))for row in states),source_u=tuple(map(float,u)),
            t_s=tuple(map(float,np.r_[0.,np.cumsum(durations)])),targets_m=tuple(tuple(map(float,row))for row in points)))

    def verify_complete_route(self,route,approach_q,exit_q,geometry_adapter,budget=None,*,air_time_model=None):
        return verify_complete_route(route,approach_q,exit_q,geometry_adapter,budget,
            curve=self.curves[route.task_id],park_q=self.generator.config['parks'][route.robot_id]['q'],
            velocity_limits=self.velocity_limits,rail_speed=self.rail_speed,air_speed=self.air_speed,air_time_model=air_time_model)


def _validate_oracle(route,oracle):
    route.assert_identity()
    if route.status!='proposed':raise ValueError('Kinematically rejected proposals cannot be verified')
    if oracle.robot_id!=route.robot_id or oracle.tool_id!=route.tool_id:
        raise ValueError('Oracle robot/tool differs from the proposed motion')
    if hasattr(oracle,'config_path') and _sha(oracle.config_path)!=route.metadata['config_sha256']:
        raise ValueError('Oracle configuration differs from proposal')
    if not isinstance(oracle.context,VerificationContext):raise TypeError('A bound geometry oracle is required')
    if (oracle.context.robot_id,oracle.context.tool_id)!=(route.robot_id,route.tool_id):
        raise ValueError('Geometry evidence context differs from the proposed robot/tool')
    if hasattr(oracle,'workspace'):
        station=Path(oracle.workspace)/'realistic_station_20261104'
        files={'source_sha256':station/'source/source_station.json',
               'joint_model_sha256':station/'cad/joint_model.json',
               'tool_mount_sha256':station/'cad/tool_mount.json'}
        for binding,path in files.items():
            if binding in route.metadata and _sha(path)!=route.metadata[binding]:
                raise ValueError('Oracle asset binding differs from proposal: '+binding)


def _verify_stage(route,oracle,state,phase,q,times,*,curve=None,progress=None,edge_order=None,edge_duration_s=None):
    q=np.asarray(q,float);times=np.asarray(times,float)
    if (q.ndim!=2 or q.shape[1]!=7 or len(q)<2 or times.shape!=(len(q),)
            or not np.isfinite(q).all() or not np.isfinite(times).all()
            or times[0]!=0. or np.any(np.diff(times)<=0)):
        raise ValueError('Every phase requires a finite ordered q7/time curve starting at zero')
    if curve is not None:
        progress=np.asarray(progress,float)
        if (curve.reference_revision!=route.reference_revision or progress.shape!=(len(q),)
                or progress[0]!=0. or progress[-1]!=1. or np.any(np.diff(progress)<0)):
            raise ValueError('Process must preserve the complete original source order')
        fit_bound=float(curve.deviation_certificate()['maximum_upper_bound_m'])
        follow_limit=SOURCE_POSITION_TOLERANCE_M
    else:fit_bound=0.;follow_limit=SOURCE_POSITION_TOLERANCE_M
    thresholds=Thresholds(position_m=follow_limit)
    records=[];observations=[];seen=set();status='sampled_pass';reason=None
    shared_cache={}
    canonical_durations=None
    if edge_duration_s is not None:
        canonical_durations=np.asarray(edge_duration_s,float)
        if (canonical_durations.shape!=(len(q)-1,)or not np.isfinite(canonical_durations).all()
                or np.any(canonical_durations<=0.)
                or not np.allclose(canonical_durations,np.diff(times),atol=1e-9,rtol=1e-12)):
            raise ValueError('Canonical edge durations must describe the unchanged actual phase clock')
    order=list(range(len(q)-1)) if edge_order is None else list(edge_order)
    if (any(type(i) is not int for i in order) or sorted(order)!=list(range(len(q)-1))):
        raise ValueError('Verification priority must be a permutation of every original edge')
    for index in order:
        first,last=q[index],q[index+1]
        dt=float(times[index+1]-times[index])
        if canonical_durations is None:parts=max(1,math.ceil(dt/state.budget.maximum_period_s))
        else:
            # Graph and complete-cycle checks share a duration computed directly
            # from this q edge, avoiding cancellation in cumulative phase times.
            # An integer-period edge conservatively gets one extra time cell.
            parts=max(1,math.ceil(float(canonical_durations[index])/state.budget.maximum_period_s+1e-9))
            if dt/parts>state.budget.maximum_period_s:
                parts=max(parts,math.ceil(dt/state.budget.maximum_period_s+1e-9))
        for part in range(parts):
            if state.elapsed>=state.budget.time_limit_s or state.queries>=state.budget.max_queries:
                status='unresolved';reason='query_or_wall_budget_exhausted';break
            a,b=part/parts,(part+1)/parts
            qa=first.copy() if a==0. else first+a*(last-first)
            qb=last.copy() if b==1. else first+b*(last-first)
            ta=float(times[index]+a*dt);tb=float(times[index]+b*dt)
            ua=float(progress[index]+a*(progress[index+1]-progress[index])) if curve else None
            ub=float(progress[index]+b*(progress[index+1]-progress[index])) if curve else None
            context=replace(oracle.context,query_hash=signature(dict(base=oracle.context.query_hash,
                candidate_id=route.candidate_id,reference_revision=route.reference_revision,
                phase=phase,original_edge=index,part=part,q0=qa.tolist(),q1=qb.tolist(),
                source_interval=[ua,ub],time_interval_s=[ta,tb],
                oracle_alpha_basis='normalised_whole_phase_time')),direction_invariant=False)
            def query(values,alpha):
                state.before_query()
                time_s=ta+alpha*(tb-ta)
                query_started=perf_counter()
                answer=oracle.observe(values,time_s/float(times[-1]))
                query_wall=perf_counter()-query_started
                if not isinstance(answer,StateObservation):raise TypeError('Invalid geometry observation type')
                details=dict(answer.details,phase=phase,phase_time_s=time_s,
                    source_interval=[ua,ub],original_edge=index,edge_alpha=alpha,
                    reference_revision=route.reference_revision,query_wall_s=query_wall)
                error=None
                if curve is not None and answer.within_limits:
                    tcp=np.asarray(details.get('virtual_tcp_m',[]),float)
                    if tcp.shape!=(3,) or not np.isfinite(tcp).all():
                        raise ValueError('Ordered process verification needs the observed virtual TCP')
                    u=ua+alpha*(ub-ua);tracking=process_tracking(curve,u,tcp)
                    error=tracking['original_error_m']
                    details.update(source_u=u,curve_target_m=tracking['fitted_target_m'],
                        original_target_m=tracking['original_target_m'],original_tracking_error_m=error,
                        fitted_tracking_error_m=tracking['fitted_error_m'],
                        tracking_scope=tracking['policy'],fitted_error_is_diagnostic_only=True)
                if part==0 and alpha==0.:seen.add(index)
                if part==parts-1 and alpha==1.:seen.add(index+1)
                transformed=replace(answer,position_error_m=error,details=details)
                observations.append(dict(q7=list(values),**asdict(transformed)))
                return transformed
            verifier=AdaptiveEdgeVerifier(query,context,thresholds,
                max_joint_step_rad=state.budget.maximum_joint_step_rad,
                max_rail_step_m=state.budget.maximum_rail_step_m,max_depth=state.budget.max_depth,
                max_queries=max(1,state.budget.max_queries-state.queries),cache=shared_cache)
            try:answer=verifier.verify_edge(qa,qb)
            except _BudgetStop as failure:
                status='unresolved';reason=str(failure);break
            records.append(dict(original_edge=index,part=part,result=answer.to_dict()))
            if not answer.accepted:
                status=answer.status;reason='geometry_or_ordered_tracking_failure' if status=='failed' else 'adaptive_edge_budget'
                break
        if status not in ('sampled_pass','certified_safe'):break
    if status in ('sampled_pass','certified_safe'):
        if seen!=set(range(len(q))):
            status='unresolved';reason='original_node_coverage_incomplete'
        elif state.elapsed>state.budget.time_limit_s:
            status='unresolved';reason='atomic_query_finished_after_wall_budget'
        elif records and all(row['result']['status']=='certified_safe' for row in records):
            status='certified_safe'
    errors=[row['position_error_m'] for row in observations if row['position_error_m'] is not None]
    original_errors=[row['details']['original_tracking_error_m'] for row in observations
                     if 'original_tracking_error_m' in row['details']]
    return dict(status=status,phase=phase,passed=status in ('sampled_pass','certified_safe'),
        reason=reason,candidate_id=route.candidate_id,reference_revision=route.reference_revision,
        geometry_context=asdict(oracle.context),original_nodes_total=len(q),
        original_nodes_checked=sorted(seen),edge_records=records,observations=observations,
        requested_edge_order=order,
        canonical_edge_durations_used=canonical_durations is not None,
        maximum_curve_tracking_error_m=max(errors,default=None),
        maximum_original_tracking_error_m=max(original_errors,default=None),
        curve_follow_budget_m=follow_limit,fit_upper_bound_m=fit_bound,
        complete_route_accepted=False,elapsed_s=state.elapsed,queries_total=state.queries)


def verify_process(route,geometry_adapter,budget=None,*,curve=None,edge_order=None):
    _validate_oracle(route,geometry_adapter)
    if curve is None:raise ValueError('The current bound ReferenceCurve is required')
    state=_BudgetState(_budget(budget))
    return _verify_stage(route,geometry_adapter,state,'dispense',route.q,route.t_s,
                         curve=curve,progress=route.source_u,edge_order=edge_order)


_AIR_TIME_MODELS=weakref.WeakKeyDictionary()


def _air_time_model_registration(air_time_model,arm):
    """Pin stable model data/methods for this actual arm; never pin counters."""
    if air_time_model is None:return None
    if getattr(air_time_model,'arm',None)is not arm:raise ValueError('Air-time model is bound to another actual arm instance')
    for method in ('registration','durations_with_receipts','edge_durations'):
        if not callable(getattr(air_time_model,method,None)):raise TypeError('Bound air-time model lacks '+method)
    registration=json.loads(json.dumps(air_time_model.registration(),sort_keys=True,allow_nan=False))
    if not isinstance(registration,dict)or not registration:raise ValueError('Air-time model needs stable numerical/source registration')
    context=registration.get('context_sha256')
    if not isinstance(context,str)or len(context)!=64 or any(c not in '0123456789abcdef'for c in context):
        raise ValueError('Air-time registration needs a stable SHA-256 context')
    tokens=tuple((id(getattr(getattr(air_time_model,n),'__func__',getattr(air_time_model,n))),
        id(getattr(getattr(getattr(air_time_model,n),'__func__',getattr(air_time_model,n)),'__code__',None)))
        for n in ('registration','durations_with_receipts','edge_durations'))
    record=(id(arm),fingerprint(registration),tokens)
    previous=_AIR_TIME_MODELS.get(air_time_model)
    if previous is not None and previous!=record:raise ValueError('Bound air-time model registration or implementation changed')
    _AIR_TIME_MODELS[air_time_model]=record
    return registration


class _AirTimeModelCache:
    """One optional caller factory, cached by actual oracle.arm identity."""
    def __init__(self,factory=None):
        if factory is not None and not callable(factory):raise TypeError('air_time_model_factory must be callable')
        self.factory=factory;self.models={}
    def resolve(self,oracle,bound=None,check=None):
        if self.factory is not None and bound is not None:raise ValueError('Choose factory or explicit bound air-time model')
        if self.factory is None and bound is None:return None
        if check:check('before_air_time_model_binding')
        if self.factory is not None:
            key=id(oracle.arm);previous=self.models.get(key)
            if previous is not None and previous[0]is oracle.arm:bound=previous[1]
            else:
                bound=self.factory(oracle)
                if bound is None:raise ValueError('Explicit timing factory returned None; no legacy timing fallback')
                self.models[key]=(oracle.arm,bound)
        _air_time_model_registration(bound,oracle.arm)
        if check:check('after_air_time_model_binding')
        return bound


def _air_timing(q,arm,velocity_limits,rail_speed,air_speed,*,air_time_model=None,check_budget=None):
    """Canonical durations plus model receipts; None delegates unchanged math."""
    if air_time_model is None:return _air_edge_durations(q,arm,velocity_limits,rail_speed,air_speed),None
    if check_budget:check_budget('before_air_time_model')
    values=np.array(q,dtype=float,copy=True);limits=np.array(velocity_limits,dtype=float,copy=True)
    if (values.ndim!=2 or values.shape[1:]!=(7,)or len(values)<2 or not np.isfinite(values).all()
            or limits.shape!=(6,)or not np.isfinite(limits).all()or np.any(limits<=0.)
            or np.any(limits>np.deg2rad([150.,150.,150.,370.,330.,381.]))
            or not math.isfinite(rail_speed)or not 0.<rail_speed<=.35
            or not math.isfinite(air_speed)or not 0.<air_speed<=1.):
        raise ValueError('Finite q7 and original-or-lower air/rail/joint speed ceilings required')
    original_values=values.copy();original_limits=limits.copy()
    registration=_air_time_model_registration(air_time_model,arm);began=perf_counter()
    durations,receipts=air_time_model.durations_with_receipts(values,velocity_limits=limits,rail_speed=rail_speed,air_speed=air_speed)
    durations=np.asarray(durations,float)
    timing=dict(registration=registration,canonical_edge_durations_s=durations.tolist(),
        segment_receipts=json.loads(json.dumps(receipts,allow_nan=False)),timing_wall_s=perf_counter()-began)
    if check_budget:
        try:check_budget('after_air_time_model')
        except Exception as error:error.air_time_model_receipt=timing;raise
    if (not np.array_equal(values,original_values)or not np.array_equal(limits,original_limits)
            or _air_time_model_registration(air_time_model,arm)!=registration or durations.shape!=(len(values)-1,)
            or not np.isfinite(durations).all()or np.any(durations<=0.)or not isinstance(receipts,list)
            or len(receipts)!=len(durations)):
        raise ValueError('Air-time model returned invalid duration coverage or changed its registration')
    minimum=np.maximum(np.abs(np.diff(values[:,0]))/rail_speed,np.max(np.abs(np.diff(values[:,1:],axis=0))/limits,axis=1))
    if np.any(durations<minimum):raise ValueError('Air-time model exceeds rail or joint speed limits')
    for duration,receipt in zip(durations,receipts):
        if (not isinstance(receipt,dict)or receipt.get('duration_s')!=duration
                or receipt.get('context_sha256')!=registration['context_sha256']):
            raise ValueError('Canonical duration differs from its registered segment receipt')
    if check_budget:
        try:check_budget('after_air_time_receipt_validation')
        except Exception as error:error.air_time_model_receipt=timing;raise
    return durations.copy(),timing


def _air_edge_durations(q,arm,velocity_limits,rail_speed,air_speed,*,air_time_model=None):
    if air_time_model is not None:return _air_timing(q,arm,velocity_limits,rail_speed,air_speed,air_time_model=air_time_model)[0]
    values=np.asarray(q,float)
    if values.ndim!=2 or values.shape[1]!=7 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('Air motion requires two or more finite q7 states')
    limits=np.asarray(velocity_limits,float)
    if (limits.shape!=(6,)or not np.isfinite(limits).all()or np.any(limits<=0.)
            or not math.isfinite(rail_speed)or rail_speed<=0.
            or not math.isfinite(air_speed)or air_speed<=0.):
        raise ValueError('Finite positive air/joint/rail speed limits are required')
    radii=_tcp_axis_radii(arm)
    durations=[]
    for first,last in zip(values,values[1:]):
        difference=np.abs(last-first)
        point_first=arm.process_point(first)[0];point_last=arm.process_point(last)[0]
        distance=float(np.linalg.norm(point_last-point_first))
        if radii is not None:
            distance=max(distance,float(difference[0])+math.fsum(float(a*b)for a,b in zip(difference[1:],radii)))
        durations.append(max(.001,distance/air_speed,float(difference[0])/rail_speed,
            max(float(a/b)for a,b in zip(difference[1:],limits)))*1.05)
    return np.asarray(durations,float)


def _air_times(q,arm,velocity_limits,rail_speed,air_speed,*,air_time_model=None):
    return np.r_[0.,np.cumsum(_air_edge_durations(q,arm,velocity_limits,rail_speed,air_speed,air_time_model=air_time_model))]


def verify_complete_route(route,approach_q,exit_q,geometry_adapter,budget=None,*,curve,
                          park_q=None,velocity_limits=None,rail_speed=.35,air_speed=1.,air_time_model=None):
    _validate_oracle(route,geometry_adapter)
    if getattr(geometry_adapter,'peer_query',None) is not None:
        raise ValueError('Complete single-robot park checks require static peer parks; moving peers use the station clock checker')
    if park_q is None:park_q=geometry_adapter.config['parks'][route.robot_id]['q']
    park_q=_state(park_q)
    approach=np.asarray(approach_q,float);exit_path=np.asarray(exit_q,float)
    if (approach.ndim!=2 or exit_path.ndim!=2 or approach.shape[1:]!=(7,) or exit_path.shape[1:]!=(7,)
            or len(approach)<2 or len(exit_path)<2):
        raise ValueError('Finite seven-axis approach and exit paths are required')
    if (not np.allclose(approach[0],park_q,atol=1e-9,rtol=0.)
            or not np.allclose(approach[-1],route.q[0],atol=1e-9,rtol=0.)
            or not np.allclose(exit_path[0],route.q[-1],atol=1e-9,rtol=0.)
            or not np.allclose(exit_path[-1],park_q,atol=1e-9,rtol=0.)):
        raise ValueError('Approach, process and independent exit do not form one continuous park cycle')
    limits=np.asarray(velocity_limits if velocity_limits is not None else np.deg2rad([150,150,150,370,330,381]),float)
    state=_BudgetState(_budget(budget))if air_time_model is not None else None
    def timing_budget(stage):
        if state is not None and state.elapsed>=state.budget.time_limit_s:raise _BudgetStop('air_time_model_wall_budget:'+stage)
        deadline=getattr(geometry_adapter,'deadline',None)
        source_clock=getattr(geometry_adapter,'clock',perf_counter)
        if deadline is not None and source_clock()>=deadline:raise _BudgetStop('global_wall_during_air_time_model:'+stage)
    if air_time_model is None:
        approach_durations=_air_edge_durations(approach,geometry_adapter.arm,limits,rail_speed,air_speed)
        exit_durations=_air_edge_durations(exit_path,geometry_adapter.arm,limits,rail_speed,air_speed)
        timing={}
    else:
        approach_durations,first=_air_timing(approach,geometry_adapter.arm,limits,rail_speed,air_speed,
            air_time_model=air_time_model,check_budget=timing_budget)
        exit_durations,last=_air_timing(exit_path,geometry_adapter.arm,limits,rail_speed,air_speed,
            air_time_model=air_time_model,check_budget=timing_budget)
        timing=dict(approach=first,exit=last)
    approach_t=np.r_[0.,np.cumsum(approach_durations)];exit_t=np.r_[0.,np.cumsum(exit_durations)]
    if state is None:state=_BudgetState(_budget(budget))
    stages={}
    for phase,values,times,reference,u,durations in (
            ('approach',approach,approach_t,None,None,approach_durations),
            ('dispense',route.q,route.t_s,curve,route.source_u,None),
            ('exit',exit_path,exit_t,None,None,exit_durations)):
        report=_verify_stage(route,geometry_adapter,state,phase,values,times,curve=reference,progress=u,edge_duration_s=durations)
        stages[phase]=report
        if air_time_model is not None and phase in timing:
            report['air_time_model']=timing[phase]['registration']
            report['canonical_air_edge_durations_s']=timing[phase]['canonical_edge_durations_s']
        if not report['passed']:break
    accepted=len(stages)==3 and all(report['passed'] for report in stages.values())
    result=dict(status='verified_complete_single_robot_route' if accepted else 'incomplete_or_failed_cycle',
        accepted=accepted,scope='complete_single_robot_park_cycle_against_static_peers',
        candidate_id=route.candidate_id,reference_revision=route.reference_revision,
        stages=stages,queries=state.queries,elapsed_s=state.elapsed,
        durations_s=dict(approach=float(approach_t[-1]),dispense=route.duration_s,exit=float(exit_t[-1])),
        joint_station_schedule_verified=False,acceleration_and_jerk_validated=False)
    if air_time_model is not None:
        result.update(air_time_model=_air_time_model_registration(air_time_model,geometry_adapter.arm),air_time_details=timing)
        try:timing_budget('before_complete_report_return')
        except _BudgetStop as error:error.complete_verification=result;raise
    return result


def connect_with_experience(route,geometry_adapter,park_q,budget=None,*,max_checks=80):
    """Find entry and exit independently; returned connectors remain a proposal.

    The graph includes process states as potential closed-gun anchor nodes.
    Source process order is enforced later by verify_complete_route. The exit
    starts at the actual process end and is not a reversal of the entry path.
    """
    _validate_oracle(route,geometry_adapter)
    if getattr(geometry_adapter,'peer_query',None) is not None:
        raise ValueError('An undirected experience graph requires stationary peers')
    state=_BudgetState(_budget(budget));park_q=_state(park_q)
    context=replace(geometry_adapter.context,query_hash=signature(dict(
        base=geometry_adapter.context.query_hash,candidate_id=route.candidate_id,
        phase='closed_gun_anchor_graph',position_tracking=False)),direction_invariant=True)
    def query(q,alpha):
        state.before_query();answer=geometry_adapter.observe(q,alpha)
        return replace(answer,position_error_m=None)
    verifier=AdaptiveEdgeVerifier(query,context,Thresholds(),
        max_joint_step_rad=state.budget.maximum_joint_step_rad,
        max_rail_step_m=state.budget.maximum_rail_step_m,
        max_depth=state.budget.max_depth,max_queries=state.budget.max_queries)
    graph=ExperienceGraph(geometry_adapter.limits,[3.,1.,1.,1.,.5,.5,.5],
        verifier.verify_edge,static_closed_gun_geometry=True)
    park=graph.add_node(park_q)
    ids=[graph.add_node(q) for q in route.q]
    for first,last in zip(ids,ids[1:]):graph.add_edge(first,last)
    for index in np.unique(np.linspace(0,len(ids)-1,min(9,len(ids)),dtype=int)):
        graph.add_edge(park,ids[int(index)])
    try:
        approach=graph.connect(park_q,route.q[0],max_checks=max_checks,time_limit_s=state.budget.time_limit_s)
        if approach.get('q') is None:
            return dict(status='approach_unresolved',accepted=False,approach=approach,
                        queries=state.queries,elapsed_s=state.elapsed)
        remaining=max(1e-9,state.budget.time_limit_s-state.elapsed)
        exit_path=graph.connect(route.q[-1],park_q,max_checks=max_checks,time_limit_s=remaining)
    except _BudgetStop:
        return dict(status='connector_budget_exhausted',accepted=False,queries=state.queries,elapsed_s=state.elapsed)
    return dict(status='proposed_complete_cycle' if exit_path.get('q') is not None else 'exit_unresolved',
        accepted=False,approach_q=approach['q'],exit_q=exit_path.get('q'),
        entry_evidence=approach,exit_evidence=exit_path,queries=state.queries,elapsed_s=state.elapsed,
        requires_full_process_and_complete_cycle_verification=True)
