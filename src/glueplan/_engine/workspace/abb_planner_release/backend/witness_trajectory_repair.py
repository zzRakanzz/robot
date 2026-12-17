"""Scene-independent controller for verification-driven local trajectory repair.

Kinematics, CAD diagnosis and the full verifier are supplied by the active scene.
Search routes are never granted physical acceptance by this controller.
"""
from copy import deepcopy
import numpy as np
from coupled_window_repair import repair_window


def refine_trajectory(q, source_u, initial_failure, binding, *, diagnose_site,
                      validate_trajectory, point_and_jacobian, model_value,
                      bounds, axis_step_limits, model_radius, numerical_guard_m,
                      budget_available, state=None, maximum_rounds=32,fixed_node_indices=(),on_progress=lambda **kw:None):
    if state is None:
        state=dict(schema='witness_trajectory_repair_state/v1',binding=deepcopy(binding),
            base_q=np.asarray(q,float).tolist(),source_u=list(source_u),search_q=np.asarray(q,float).tolist(),
            failure=deepcopy(initial_failure),sites={},history=[],phase='diagnose',terminal=False)
    else:
        state=deepcopy(state)
        if state['binding']!=binding or state['base_q']!=np.asarray(q,float).tolist()or state['source_u']!=list(source_u):
            raise ValueError('Trajectory repair belongs to a different original route or scene')
    base=np.asarray(state['base_q']);search=np.asarray(state['search_q'])
    while len(state['history'])<maximum_rounds:
        if not budget_available():return dict(status='pending',state=state,verification=None)
        if state['phase']=='validate':
            verification=validate_trajectory(search,state['window'])
            if verification['status']=='pending':return dict(status='pending',state=state,verification=verification)
            state['history'][-1]['verification']=verification
            if verification['status']=='passed':
                state.update(phase='done',terminal=True)
                return dict(status='passed',state=state,verification=verification)
            failure=verification['failure']
            if failure['reason']!='body_or_self_clearance':
                state.update(phase='done',terminal=True)
                return dict(status='requires_reference_refinement',state=state,verification=verification)
            state.update(failure=failure,phase='diagnose');state.pop('diagnosis',None)
        failure=state['failure']
        for witness in [failure,*failure.get('additional_failures',[])]:
            edge=witness.get('joint_edge')or witness
            j=int(edge['segment']);alpha=float(edge['alpha'])
            key=str(j);site=state['sites'].setdefault(key,dict(alphas=[],deficit_m=0.))
            if alpha not in site['alphas']:site['alphas'].append(alpha)
            site['deficit_m']=max(site['deficit_m'],.001-min(witness['observation']['minimum_body_m'],witness['observation']['self_clearance_m']))
        # Optimize the connected defect region containing the first witness.
        # A disjoint later region stays recorded for its own subsequent repair.
        j=int((failure.get('joint_edge')or failure)['segment'])
        component={j};changed=True
        while changed:
            expanded=component|{int(k)for k in state['sites']if any(abs(int(k)-a)<=1 for a in component)}
            changed=expanded!=component;component=expanded
        left,right=min(component),max(component);state['window']=[left,right]
        diagnosis=state.setdefault('diagnosis',{})
        for k in sorted(component):
            for a in sorted(set([0.,1.,*state['sites'][str(k)]['alphas']])):
                identity=str(k)+':'+float(a).hex()
                if identity in diagnosis:continue
                if not budget_available():return dict(status='pending',state=state,verification=None)
                measured=diagnose_site(search,k,a)
                if measured['status']=='pending':return dict(status='pending',state=state,verification=None)
                diagnosis[identity]=dict(segment=k,alpha=a,models=measured['models'])
        groups=[]
        for k in sorted(component):
            models=[dict(model,constraint_alpha=row['alpha'])for row in diagnosis.values()
                    if row['segment']==k for model in row['models']]
            groups.append(dict(edge_index=k-left,models=models,witness_alphas=state['sites'][str(k)]['alphas']))
        if any(not group['models']for group in groups):
            state.update(phase='done',terminal=True)
            return dict(status='local_geometry_model_unavailable',state=state,verification=None)
        reserve=max(5e-6,2.*max(state['sites'][str(k)]['deficit_m']for k in component))
        result=repair_window(base[left:right+2],search[left:right+2],bounds,axis_step_limits,groups,
            point_and_jacobian=point_and_jacobian,model_value=model_value,
            minimum_separation_m=.001+numerical_guard_m+1e-6,
            desired_separation_m=.001+numerical_guard_m+reserve,
            budget_available=budget_available,model_radius=model_radius,
            solver_state=(state.get('pending_optimization')or{}).get('solver_state'),
            fixed_node_indices=[k-left for k in fixed_node_indices if left<=k<=right+1])
        if result['status']=='budget_pending':
            state['pending_optimization']=result
            return dict(status='pending',state=state,verification=None)
        state.pop('pending_optimization',None)
        state['history'].append(dict(round=len(state['history'])+1,window_nodes=[left,right+1],optimization=result))
        on_progress(round=len(state['history']),window_nodes=[left,right+1],optimization_status=result['status'])
        if result['status']!='candidate':
            state.update(phase='done',terminal=True)
            return dict(status='requires_alternative_execution_mode',state=state,verification=None)
        search[left:right+2]=result['candidate_q'];state.update(search_q=search.tolist(),phase='validate')
    state.update(phase='done',terminal=True)
    return dict(status='finite_window_repair_rounds_exhausted',state=state,verification=None)
