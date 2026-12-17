"""Reconsider untested joins when either checked component has grown."""
import numpy as np


def nearest_untried_pair(initial_frontiers, process_nodes, expansions, axis_speeds):
    tested={(r['node_id'],r['chosen_initial_frontier'])for r in expansions
            if type((r.get('direct_to_initial_frontier')or{}).get('valid'))is bool
            and(r.get('direct_to_initial_frontier')or{}).get('reason')!='budget_pending'}
    speed=np.asarray(axis_speeds,float);best=None;best_key=None
    for node in process_nodes:
        q=np.asarray(node['q7'],float)
        for front in initial_frontiers:
            if(node['node_id'],front['frontier_id'])in tested:continue
            gap=float(np.max(np.abs(q-np.asarray(front['q7']))/speed))
            cost=float(node['g_s']+front['initial_path_cost_s'])
            key=(gap,cost,node['node_id'],front['frontier_id'])
            if best_key is None or key<best_key:
                best_key=key;best=dict(node_id=node['node_id'],frontier_id=front['frontier_id'],process_q7=node['q7'],initial_q7=front['q7'],axis_time_s=gap,known_component_cost_s=cost,connection_verified=False)
    return best
