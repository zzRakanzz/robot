"""Incremental exact-node air-route graph used by the bridge planning loop."""
import heapq
import numpy as np

class RetainedAirGraph:
    def __init__(self,edges=()):
        self.edges=[];self.graphs={};self.component_cache={};self.task_modes=[];self.initial_states={}
        for edge in edges:self.add_edge(edge)

    def add_edge(self,edge):
        rid=edge['robot_id'];a,b=map(tuple,edge['q7']);dt=edge['time_s'][-1]-edge['time_s'][0]
        if a==b:return
        if dt<=0:raise ValueError('Nonpositive retained motion time')
        graph=self.graphs.setdefault(rid,{})
        if graph.get(a,{}).get(b,(float('inf'),))[0]<=dt:return
        eid=len(self.edges);self.edges.append(edge)
        self.component_cache.clear()
        for u,v,reverse in ((a,b,False),(b,a,True)):
            graph.setdefault(u,{})[v]=(dt,eid,reverse);graph.setdefault(v,{})

    def configure_tasks(self,modes,initial_states):
        self.task_modes=list(modes);self.initial_states=initial_states;self.component_cache.clear()

    def component(self,robot,state):
        key=robot,tuple(state)
        if key in self.component_cache:return self.component_cache[key]
        todo=[tuple(state)];nodes=set();graph=self.graphs.get(robot,{})
        while todo:
            node=todo.pop()
            if node in nodes:continue
            nodes.add(node);todo.extend(v for v in graph.get(node,{})if v not in nodes)
        tasks={m['task_id']for m in self.task_modes if m['robot_id']==robot and tuple(m['process_first_q7'])in nodes}
        initial=self.initial_states.get(robot,{}).get('q7')
        answer=dict(key=(robot,min(nodes)),task_ids=tasks,contains_initial=initial is not None and tuple(initial)in nodes)
        for node in nodes:self.component_cache[robot,node]=answer
        return answer

    def initial_gap_s(self,robot,process,axis_speeds):
        """Shortest possible axis travel between sampled endpoints, ignoring obstacles."""
        from scipy.spatial import cKDTree
        home=self.initial_states[robot]['q7']
        initial=self.component(robot,home)
        nodes=[q for (rid,q),component in self.component_cache.items()
               if rid==robot and component is initial]
        speeds=np.asarray(axis_speeds,float)
        tree=cKDTree(np.asarray(nodes)/speeds)
        distance,_=tree.query(np.asarray(process)/speeds,p=np.inf)
        return float(np.min(distance))

    def request_priority(self,request,attempts):
        a=self.component(request['robot_id'],request['source_q7']);b=self.component(request['robot_id'],request['target_q7'])
        pair=tuple(sorted((a['key'],b['key'])))
        # A task can already have another mode connected to an initial state.
        # Count newly covered tasks, not all modes/tasks in the target component.
        initial_tasks={robot:self.component(robot,state['q7'])['task_ids']
            for robot,state in self.initial_states.items()if state.get('q7')is not None}
        globally_covered=set().union(*initial_tasks.values())if initial_tasks else set()
        reachable_gain=(b['task_ids']if a['contains_initial']else
                        a['task_ids']if b['contains_initial']else set())
        newly_covered=reachable_gain-globally_covered
        newly_robot_connected=reachable_gain-initial_tasks.get(request['robot_id'],set())
        gain=len(newly_covered)
        option=request.get('bidirectional_experience_seeds',request['nearest_retained_tail_seeds'])[0]
        score=(attempts.get(pair,0),-gain,-len(a['task_ids']|b['task_ids']),option['axis_time_lower_bound_s'],request['bridge_id'])
        return score,pair,dict(new_initial_connected_task_count=gain,
            new_initial_connected_task_ids=sorted(newly_covered),
            new_robot_initial_connected_task_count=len(newly_robot_connected),
            new_robot_initial_connected_task_ids=sorted(newly_robot_connected),
            already_globally_initial_connected_task_count=len(globally_covered),
            gain_basis='target_tasks_minus_union_of_all_registered_initial_components',
            source_component_tasks=sorted(a['task_ids']),target_component_tasks=sorted(b['task_ids']),
            prior_component_pair_attempts=attempts.get(pair,0))

    def connection_seeds(self,request,limit=3,*,axis_speeds):
        """Find nearby actual nodes after each newly retained search prefix."""
        graph=self.graphs.get(request['robot_id'],{})
        def distances(start):
            start=tuple(start);cost={start:0.};queue=[(0.,start)]
            while queue:
                value,node=heapq.heappop(queue)
                if value!=cost[node]:continue
                for nxt,(duration,_,_)in graph.get(node,{}).items():
                    new=value+duration
                    if new<cost.get(nxt,float('inf')):
                        cost[nxt]=new;heapq.heappush(queue,(new,nxt))
            return cost
        sd=distances(request['source_q7']);td=distances(request['target_q7'])
        left=list(sd);right=list(td);speed=np.asarray(axis_speeds,float)
        right_scaled=np.asarray(right)/speed;ranked=[]
        for offset in range(0,len(left),32):
            distance=np.max(np.abs(np.asarray(left[offset:offset+32])[:,None,:]/speed-right_scaled[None,:,:]),axis=2)
            for i,row in enumerate(distance):
                for j in np.argsort(row)[:3]:
                    a,b=left[offset+i],right[int(j)]
                    ranked.append((float(row[j]),sd[a]+td[b],a,b))
        ranked.sort();seeds=[];selected=[]
        positioning_diversity=any(p in {'LINK01','LINK02','LINK03','LINK04'}
            for p in request.get('limiting_collision_parts',[]))
        positioning_scale=np.asarray([.10,.15,.15,.15])
        for metric,cost,a,b in ranked:
            scaled=(np.r_[np.asarray(a)[:4]/positioning_scale,np.asarray(b)[:4]/positioning_scale]
                if positioning_diversity else np.r_[np.asarray(a)/speed,np.asarray(b)/speed])
            threshold=1. if positioning_diversity else .03
            if any(float(np.max(np.abs(scaled-v)))<threshold for v in selected):continue
            selected.append(scaled)
            prefix_request=dict(request,target_q7=list(a),target_tool_symbol=request['source_tool_symbol'])
            tail_request=dict(request,source_q7=list(b),source_tool_symbol=request['target_tool_symbol'])
            prefix=self.connect(prefix_request)['static_components'][0]
            tail=self.connect(tail_request)['static_components'][0]
            prefix={k:v for k,v in prefix.items()if k!='kind'};tail={k:v for k,v in tail.items()if k!='kind'}
            seeds.append(dict(source_q7=list(a),q7=list(b),axis_time_lower_bound_s=metric,retained_duration_s=cost,
                retained_prefix_from_source=prefix,retained_tail_to_target=tail,incremental_search_graph=True,
                anchor_diversity_basis='rail_and_positioning_joints'if positioning_diversity else'all_seven_axes',
                limiting_collision_parts=request.get('limiting_collision_parts',[])))
            if len(seeds)>=limit:break
        return seeds

    def add_bridge(self,bridge,source_file):
        if not bridge.get('bridge_component_connected')or not bridge.get('fresh_bridge_sampling_verified'):return
        for i in range(len(bridge['q7'])-1):
            self.add_edge(dict(robot_id=bridge['robot_id'],q7=bridge['q7'][i:i+2],
                time_s=[0.,bridge['time_s'][i+1]-bridge['time_s'][i]],tool_symbols=bridge['tool_symbols'][i:i+2],
                source_path_id=bridge['bridge_id'],source_first_node=i,source_last_node=i+1,
                source_slices=[dict(source_result_file=source_file,bridge_id=bridge['bridge_id'],
                    first_node=i,last_node=i+1)]))

    def connect(self,request):
        graph=self.graphs.get(request['robot_id'],{});start=tuple(request['source_q7']);goal=tuple(request['target_q7'])
        distance={start:0.};previous={};queue=[(0.,start)]
        while queue:
            cost,node=heapq.heappop(queue)
            if cost!=distance[node]:continue
            if node==goal:break
            for nxt,(dt,eid,reverse)in graph.get(node,{}).items():
                new=cost+dt
                if new<distance.get(nxt,float('inf')):
                    distance[nxt]=new;previous[nxt]=(node,eid,reverse);heapq.heappush(queue,(new,nxt))
        if goal not in distance:return None
        route=[];node=goal
        while node!=start:
            parent,eid,reverse=previous[node];route.append((eid,reverse));node=parent
        route.reverse();q=[list(start)];time=[0.];tools=[request['source_tool_symbol']];events=[];slices=[]
        for eid,reverse in route:
            edge=self.edges[eid];i,j=(1,0)if reverse else(0,1)
            if tools[-1]!=edge['tool_symbols'][i]:
                events.append(dict(time_s=time[-1],q7=q[-1],from_tool=tools[-1],to_tool=edge['tool_symbols'][i],glue_on=False))
                tools[-1]=edge['tool_symbols'][i]
            q.append(edge['q7'][j]);time.append(time[-1]+edge['time_s'][-1]-edge['time_s'][0]);tools.append(edge['tool_symbols'][j])
            slices.append(dict(edge,reverse=reverse))
        if tools[-1]!=request['target_tool_symbol']:
            events.append(dict(time_s=time[-1],q7=q[-1],from_tool=tools[-1],to_tool=request['target_tool_symbol'],glue_on=False));tools[-1]=request['target_tool_symbol']
        prefix=dict(q7=q,time_s=time,tool_symbols=tools,nozzle_selection_events=events,source_slices=slices,
            original_geometric_edges_retained=True,current_sampling_gap_check_required=True,current_joint_verified=False)
        tail=dict(q7=[list(goal)],time_s=[0.],tool_symbols=[request['target_tool_symbol']],nozzle_selection_events=[])
        return dict(**{k:request[k]for k in ('bridge_id','robot_id','source_task_id','target_task_id','source_q7','target_q7','source_tool_symbol','target_tool_symbol')},
            status='body_self_component_connected',method='incremental_retained_component_feedback',
            q7=q,time_s=time,tool_symbols=tools,nozzle_selection_events=events,glue_on=[False]*len(q),
            bridge_component_connected=True,fresh_bridge_sampling_verified=True,body_self_verified=False,
            retained_prefix_sampling_pending=len(q)>1,retained_tail_sampling_pending=False,
            current_batch_geometry_queries=0,static_components=[dict(kind='retained_prefix',**prefix),dict(kind='retained_tail',**tail)],
            accepted=False,current_joint_verified=False)
