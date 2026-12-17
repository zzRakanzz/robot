"""Generate intermediate poses for a blocked gun-off span using the shared kernel.

The caller supplies current geometry callbacks; outputs remain proposals until
the complete modified air path and common robot timeline have been checked.
"""
from copy import deepcopy
from math import isfinite
from hashlib import sha256
import json


def splice_recovered_span(path,first,last,recovered,*,protected_indices=(),physical_tool_symbols=()):
    q=path['q7'];t=path['time_s'];n=len(q)
    if not 0<=first<last<n:raise ValueError('Invalid original air span')
    if any(path.get('glue_on',[False]*n)):raise ValueError('Gun-off paths only')
    if any(first<int(k)<last for k in protected_indices):raise ValueError('Cannot remove an occupied waiting node')
    tools=path.get('tool_symbols')or[path['tool_symbol']]*n
    if len(set(tools[first:last+1]))!=1 and not set(tools[first:last+1])<=set(physical_tool_symbols):
        raise ValueError('Outlet changes require an established same physical assembly')
    rq=recovered['q7'];rt=recovered['time_s'];symbol=tools[first]
    if(len(rq)<2 or len(rt)!=len(rq)or rq[0]!=q[first]or rq[-1]!=q[last]or rt[0]!=0
       or any(b<=a for a,b in zip(rt,rt[1:]))or not all(isfinite(v)for v in rt)
       or any(len(p)!=len(q[0])or not all(isfinite(v)for v in p)for p in rq)):
        raise ValueError('Recovery must preserve exact directed endpoints and finite motion times')
    recovered_tools=recovered.get('tool_symbols')or[symbol]*(len(rq)-1)+[tools[last]]
    if(any(recovered.get('glue_on',[False]*len(rq)))or len(recovered_tools)!=len(rq)
       or recovered_tools[0]!=symbol or recovered_tools[-1]!=tools[last]
       or not set(recovered_tools)<=set(physical_tool_symbols or[symbol])):
        raise ValueError('Recovery must retain process IO and endpoint outlet states')
    if rt[-1]>=t[last]-t[first]-1e-9:return None
    new=deepcopy(path);saving=t[last]-t[first]-rt[-1]
    new.update(q7=q[:first]+deepcopy(rq)+q[last+1:],
        time_s=t[:first]+[t[first]+v for v in rt]+[v-saving for v in t[last+1:]],
        tool_symbols=tools[:first]+recovered_tools+tools[last+1:],
        source_node_indices=list(range(first))+[first]+[None]*(len(rq)-2)+[last]+list(range(last+1,n)),
        source_slices=[],accepted=False,joint_verified=False,current_connection_verified=False,
        static_geometry_path_reused=False,body_self_verified=False,static_component=None,
        candidate_kind='contact_guided_new_intermediate_air_poses')
    new['glue_on']=[False]*len(new['q7']);new['nozzle_selection_events']=[]
    new['proposal_id']='contact_air:'+sha256(json.dumps([path['proposal_id'],new['q7'],new['time_s'],new['tool_symbols']],separators=(',',':')).encode()).hexdigest()
    for i in range(1,len(new['q7'])):
        if new['tool_symbols'][i]!=new['tool_symbols'][i-1]:
            new['nozzle_selection_events'].append(dict(time_s=new['time_s'][i],q7=new['q7'][i],
                from_tool=new['tool_symbols'][i-1],to_tool=new['tool_symbols'][i],gun_on=False))
    return new


def plan_contact_air_span(path,first,last,*,robot_id,profile_id,physical_scene,
                          callbacks,physical_tool_symbols,ranker,required_separation_m,protected_indices=(),
                          checkpoint=None,on_record=lambda _:None):
    from component_connection_feedback import plan_component_connection,FRONTIER_SERVICE_POLICY,COLLISION_FEEDBACK_POLICY
    # Validate boundaries before performing any new geometry queries.
    if not 0<=first<last<len(path['q7']):raise ValueError('Invalid original air span')
    if not isfinite(required_separation_m)or required_separation_m<=0:raise ValueError('Positive scene-defined clearance required')
    template=dict(q7=[path['q7'][first],path['q7'][last]],time_s=[0.,max(1.,path['time_s'][last]-path['time_s'][first])])
    splice_recovered_span(path,first,last,template,protected_indices=protected_indices,physical_tool_symbols=physical_tool_symbols)
    tools=path.get('tool_symbols')or[path['tool_symbol']]*len(path['q7']);tool=tools[first]
    request=dict(bridge_id='air_span:'+str(path['proposal_id'])+f':{first}:{last}',robot_id=robot_id,
        tool_symbol=tool,source_q7=path['q7'][first],target_q7=path['q7'][last],
        source_task_id='@air_span_start',target_task_id='@air_span_end',
        source_tool_symbol=tool,target_tool_symbol=tools[last],profile_id=profile_id,physical_scene=physical_scene,
        frontier_service_policy_id=FRONTIER_SERVICE_POLICY,collision_feedback_policy_id=COLLISION_FEEDBACK_POLICY)
    driver=plan_component_connection([],request,
        frontier_records=[dict(q7=request['source_q7'],source_reference=dict(path_id=path['proposal_id'],node_index=first))],
        axis_limits=callbacks.limits,axis_speeds=callbacks.speeds,axis_resolution=callbacks.resolution,
        physical_tool_symbols=physical_tool_symbols,observe=callbacks.observe,edge_check=callbacks.edge_check,
        part_transforms_at=callbacks.part_transforms_at,tcp_at=callbacks.tcp_at,contact_models=callbacks.contact_models,
        budget=callbacks.budget,air_speed_m_s=callbacks.air_speed_m_s,proposal_required_separation_m=required_separation_m,
        retained_contact_models=callbacks.retained_contact_models,resume_checkpoint=checkpoint,
        action_ranker=ranker.rank_actions,on_record=on_record)
    candidates=[]
    for recovered in driver['completed_paths']:
        # The geometric kernel moves with one selected virtual outlet. All
        # physical heads remain installed. Select the required endpoint outlet
        # after reaching that pose with the gun off, before the next segment.
        recovered=deepcopy(recovered)
        recovered['tool_symbols'][-1]=tools[last]
        candidate=splice_recovered_span(path,first,last,recovered,protected_indices=protected_indices,physical_tool_symbols=physical_tool_symbols)
        if candidate is not None:candidates.append(candidate)
    return dict(driver=driver,candidates=candidates,accepted=False,joint_verified=False,
                full_path_static_and_common_clock_reverification_required=True)
