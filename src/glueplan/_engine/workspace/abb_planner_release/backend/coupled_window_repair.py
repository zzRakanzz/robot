"""Adaptive local-window null-space optimization with measured witness planes."""
from functools import lru_cache
from time import perf_counter
import numpy as np
from scipy.optimize import minimize


class _BudgetStop(Exception):pass


def repair_window(q_base, q_seed, bounds, axis_step_limits, edge_models, *,
                  point_and_jacobian, model_value, minimum_separation_m,
                  desired_separation_m, budget_available, model_radius,
                  maximum_iterations=64,solver_state=None,fixed_node_indices=()):
    began=perf_counter();base=np.asarray(q_base,float);seed=np.asarray(q_seed,float)
    nodes,axes=base.shape;size=nodes*axes;steps=np.asarray(axis_step_limits,float)
    limits=np.asarray(bounds,float);radius=np.asarray(model_radius,float)
    lower=np.maximum(base-steps,limits[:,0]);upper=np.minimum(base+steps,limits[:,1]);fixed=set(fixed_node_indices)
    evaluations=[]
    for group in edge_models:
        j=group['edge_index'];alphas=sorted(set([0.,.25,.5,.75,1.,*group['witness_alphas']]))
        for m in group['models']:
            reference=np.asarray(m['reference_q7'],float)
            alpha=float(m['constraint_alpha'])
            if(alpha==0. and j in fixed)or(alpha==1. and j+1 in fixed):continue
            supported=(j,)if alpha==0. else(j+1,)if alpha==1. else(j,j+1)
            for k in supported:lower[k]=np.maximum(lower[k],reference-radius);upper[k]=np.minimum(upper[k],reference+radius)
            evaluations.append((j,alpha,m))
    for k in fixed:lower[k]=np.maximum(lower[k],base[k]);upper[k]=np.minimum(upper[k],base[k])
    if np.any(lower>upper):return dict(status='model_support_does_not_cover_window',candidate_q=None,physical_acceptance_claimed=False)
    if not evaluations:return dict(status='no_movable_measured_constraints',candidate_q=None,physical_acceptance_claimed=False)
    targets=np.asarray([point_and_jacobian(v)[0]for v in base]);margin_range=desired_separation_m-minimum_separation_m
    @lru_cache(maxsize=512)
    def evaluate(values):
        if not budget_available():raise _BudgetStop()
        z=np.asarray(values);q=base+z[:size].reshape(nodes,axes)*steps
        values=[point_and_jacobian(v)for v in q]
        error=(np.asarray([v[0]for v in values])-targets).ravel()
        gaps=np.asarray([model_value(m,(1.-a)*q[j]+a*q[j+1])for j,a,m in evaluations])
        return q,error,[v[1]for v in values],gaps
    free=[k for k in range(nodes)if k not in fixed]
    def eq(z):return evaluate(tuple(z))[1].reshape(nodes,3)[free].ravel()/.005
    def eq_jac(z):
        J=np.zeros((3*len(free),size+1));js=evaluate(tuple(z))[2]
        for row,k in enumerate(free):J[3*row:3*row+3,axes*k:axes*(k+1)]=js[k]*steps/.005
        return J
    def ine(z):return(evaluate(tuple(z))[3]-minimum_separation_m-margin_range*z[-1])/.001
    def ine_jac(z):
        epsilon=2e-5;J=np.empty((len(evaluations),size+1))
        for k in range(size):
            d=np.zeros(size+1);d[k]=epsilon;J[:,k]=(ine(z+d)-ine(z-d))/(2.*epsilon)
        J[:,-1]=-margin_range/.001;return J
    weights=np.tile(np.r_[4.,np.ones(axes-1)],nodes);history=[];last=np.r_[((np.clip(seed,lower,upper)-base)/steps).ravel(),0.]
    consumed=0 if solver_state is None else solver_state['completed_iterations'];callbacks=0
    if solver_state is not None:last=np.asarray(solver_state['last_normalized_step'],float)
    if consumed>=maximum_iterations:return dict(status='finite_solver_iterations_exhausted',candidate_q=None,physical_acceptance_claimed=False)
    def callback(z):
        nonlocal last,callbacks
        last=z.copy();callbacks+=1;q,error,_,gaps=evaluate(tuple(z))
        history.append(dict(iteration=consumed+callbacks,maximum_endpoint_error_m=float(np.max(np.linalg.norm(error.reshape(nodes,3),axis=1))),minimum_model_gap_m=float(gaps.min()),margin_fraction=float(z[-1])))
    try:
        result=minimize(lambda z:.5*float((weights*z[:size])@z[:size])+.1*(1.-z[-1])**2,last,
            jac=lambda z:np.r_[weights*z[:size],.2*(z[-1]-1.)],method='SLSQP',
            bounds=[*zip(((lower-base)/steps).ravel(),((upper-base)/steps).ravel()),(0.,1.)],
            constraints=([dict(type='eq',fun=eq,jac=eq_jac)]if free else[])+[dict(type='ineq',fun=ine,jac=ine_jac)],
            callback=callback,options=dict(maxiter=maximum_iterations-consumed,ftol=1e-10,disp=False))
        q,error,_,gaps=evaluate(tuple(result.x));error_max=float(np.max(np.linalg.norm(error.reshape(nodes,3),axis=1)))
        required=minimum_separation_m+margin_range*result.x[-1]
        candidate=error_max<=1e-6 and gaps.min()>=required-1e-9 and np.all(q>=lower-1e-10)and np.all(q<=upper+1e-10)
        output=dict(status='candidate'if candidate else'local_model_optimization_failed',candidate_q=q.tolist()if candidate else None,solver_success=bool(result.success),solver_message=str(result.message),solver_iterations=int(result.nit),total_solver_iterations=consumed+int(result.nit),maximum_endpoint_error_m=error_max,minimum_model_gap_m=float(gaps.min()),required_model_gap_m=float(required))
    except _BudgetStop:output=dict(status='budget_pending',candidate_q=None,solver_state=dict(completed_iterations=consumed+callbacks,last_normalized_step=last.tolist()))
    return dict(output,iterations=history,wall_s=perf_counter()-began,axis_count=axes,node_count=nodes,optimization_variables=size+1,endpoint_targets_m=targets.tolist(),physical_acceptance_claimed=False)
