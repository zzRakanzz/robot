"""Optimize a contact step jointly with the existing nonlinear TCP tolerance."""
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize,Bounds

def nonlinear_contact_step(point_and_jacobian,target_m,basis_q,radius_q,proposal_z,
                           lower_z,upper_z,A,rhs,*,maximum_iterations=48):
    target=np.asarray(target_m,float);basis=np.asarray(basis_q,float);radius=np.asarray(radius_q,float)
    proposed=np.asarray(proposal_z,float);lower=np.asarray(lower_z,float);upper=np.asarray(upper_z,float)
    A=np.asarray(A,float);rhs=np.asarray(rhs,float)
    baseline=max(0.,float(np.max(rhs)));scale=max(.001,baseline)
    # The acceptance radius remains 0.5mm; reserve one nanometre numerically.
    point_radius=.0005-1e-9;evaluations=0
    @lru_cache(maxsize=2)
    def point_at(values):
        nonlocal evaluations
        evaluations+=1
        p,J=point_and_jacobian(basis+radius*np.asarray(values))
        return np.asarray(p,float),np.asarray(J,float)*radius[None,:]
    def point_constraint(x):
        error=(point_at(tuple(x[:-1]))[0]-target)/point_radius
        return 1.-float(error@error)
    def point_gradient(x):
        p,J=point_at(tuple(x[:-1]));return np.r_[-2.*((p-target)@J)/(point_radius**2),0.]
    def objective(x):return float(x[-1]+1e-6*((x[:-1]-proposed)@(x[:-1]-proposed)))
    def gradient(x):return np.r_[2e-6*(x[:-1]-proposed),1.]
    start=np.r_[np.zeros(len(basis)),baseline/scale]
    result=minimize(objective,start,jac=gradient,method='SLSQP',
        bounds=Bounds(np.r_[lower,0.],np.r_[upper,baseline/scale]),
        constraints=[dict(type='ineq',fun=point_constraint,jac=point_gradient),
            dict(type='ineq',fun=lambda x:(A@x[:-1]-rhs)/scale+x[-1],jac=lambda x:np.column_stack((A/scale,np.ones(len(rhs)))))],
        options=dict(maxiter=maximum_iterations,ftol=1e-12))
    z=result.x[:-1];q=basis+radius*z;slack=float(result.x[-1]*scale)
    error=float(np.linalg.norm(point_at(tuple(z))[0]-target));margin=float(np.min(A@z+slack-rhs))
    box=float(max(0.,np.max(lower-z),np.max(z-upper)));usable=error<=.0005 and margin>=-1e-8 and box<=1e-10
    restoration=None
    # When SLSQP stops close to the tolerance sphere, solve a small
    # least-displacement projection in the contact half-spaces. The
    # original nonlinear tip, box and contact checks still decide.
    if (not usable and point_radius<error and margin>=-1e-8 and box<=1e-10
            and np.isfinite(z).all() and np.isfinite(error)):
        point,J=point_at(tuple(z))
        err=point-target
        delta=err*((point_radius*.99/error)-1.)
        # Equality scale is in mm. Contact rows retain their original slack.
        restored=minimize(lambda d:.5*float(d@d),np.zeros_like(z),jac=lambda d:d,
            method='SLSQP',bounds=Bounds(lower-z,upper-z),
            constraints=[dict(type='eq',fun=lambda d:(J@d-delta)*1000.,jac=lambda d:J*1000.),
                dict(type='ineq',fun=lambda d:(A@(z+d)+slack-rhs)/scale,jac=lambda d:A/scale)],
            options=dict(maxiter=12,ftol=1.e-12))
        trial=z+restored.x
        restoration=dict(initial_error_m=error,iterations=int(restored.nit),applied=False)
        if np.isfinite(trial).all():
            trial_error=float(np.linalg.norm(point_at(tuple(trial))[0]-target))
            trial_margin=float(np.min(A@trial+slack-rhs))
            trial_box=float(max(0.,np.max(lower-trial),np.max(trial-upper)))
            if trial_error<=.0005 and trial_margin>=-1.e-8 and trial_box<=1.e-10:
                z=trial;q=basis+radius*z
                error,margin,box=trial_error,trial_margin,trial_box
                restoration['applied']=True
                usable=True
    return dict(contact_projection=restoration,status='nonlinear_contact_step_proposed'if usable else'local_nonlinear_contact_step_unsolved',
        q=q.tolist(),normalized_solution_z=z.tolist(),position_error_m=error,
        model_slack_before_m=baseline,model_slack_after_m=slack,model_constraint_margin_m=margin,
        normalized_box_violation=box,iterations=int(result.nit),point_function_evaluations=evaluations,
        optimizer_success=bool(result.success),optimizer_status=int(result.status),optimizer_message=str(result.message),
        physical_state_accepted=False,real_geometry_check_required=True)


