"""Keep static evidence on unchanged directed edges of a reordered suffix."""
from collections import Counter
from math import isfinite
from time import perf_counter

from sdk_transfer_static import _edges, _groups, _processes
from sdk_gate_exchange import _tools
from sdk_exchange_assignment import _motions
from sdk_air_shortcut import verification_sample_indices
from shared_route_common_time import fingerprint, motion_path_id


def sample_edge(edge, tool, geometry, *, deadline_s, feedback=()):
    robot, a, b, ga, gb, n = edge
    if ga!=gb:
        raise ValueError('Split at physical tool changes')
    body = {0.:float('inf'), -.001:float('inf'), .001:float('inf')}
    own = float('inf')
    count = 0
    order = verification_sample_indices(n,priority_fractions=feedback) if n else [0]
    for j in order:
        if perf_counter() >= deadline_s:
            return dict(status='budget_pending',checked=count)
        q = list(a if j==0 else b if j==n else (x+(y-x)*(j/n) for x,y in zip(a,b)))
        result=geometry.check_static(robot,tool,q)
        count+=1
        scenarios=result['body_scenarios']
        if (not result['valid'] or {s['shift_m'] for s in scenarios}!=set(body)
                or not isfinite(result['self_lower_bound_m']) or result['self_lower_bound_m'] < .001
                or any(s['status']!='separated' or not isfinite(s['lower_bound_m'])
                       or s['lower_bound_m']<.001 for s in scenarios)):
            return dict(status='rejected',checked=count,failure=result,fraction=j/n if n else 0.)
        own=min(own,result['self_lower_bound_m'])
        for item in scenarios:
            body[item['shift_m']]=min(body[item['shift_m']],item['lower_bound_m'])
    if count!=n+1:
        raise ValueError('Incomplete static check')
    return dict(status='passed',checked=count,edge_sha256=fingerprint(edge),
                body_lower_bounds_m={str(k):v for k,v in body.items()},self_lower_bound_m=own)


class TailReview:
    """Observations live only within this station, profile and parent revision."""
    def __init__(self,station,geometry,source,receipt,*,physical):
        self.geometry=geometry
        self.parent=source
        self.groups=_groups(station)
        self.identity=fingerprint(physical)
        if (not physical or physical!=station.paper_physical_components
            or receipt.get('physical_components_sha256',self.identity)!=self.identity
            or source['profile_id']!=station.scenario.profile.profile_id
            or source['profile_id']!=receipt['profile_id']
            or source['run_id']!=receipt['execution_component_run_id']
            or source['assignment_id']!=receipt['assignment_id']
            or source['scenario_id']!=station.scenario.scenario_id
            or receipt['status']!='complete' or receipt['selected_bridge_path_ids']
            or sorted(receipt.get('body_shifts_m',[-.001,0.,.001]))!=[-.001,0.,.001]
            or receipt.get('thresholds_m',{'body':.001,'self':.001})!={'body':.001,'self':.001}):
            raise ValueError('Static proof and parent station differ')
        motions=Counter((r,k,t,motion_path_id(r,p))for r,k,t,p in _motions(source))
        checked=Counter((a['robot_id'],a['kind'],a['task_id'],a['motion_path_id'])
                        for a in receipt['components'] if a['status']=='passed')
        if motions!=checked or len(receipt['components'])!=sum(motions.values()):
            raise ValueError('Source motions do not match static receipt')
        self.sha=fingerprint(receipt)
        self.known=set(edge for r,k,t,path in _motions(source) if k!='process'
                       for edge in _edges(r,path,self.groups))
        self.memo={}
        self.failures=[]
        self.fresh=0

    def check(self, edge, tool, deadline_s):
        if self.groups[tool]!=edge[3]:
            raise ValueError('Mismatched mounted tool')
        if edge in self.known:
            return dict(status='passed',parent=True)
        if edge not in self.memo:
            result=sample_edge(edge,tool,self.geometry,deadline_s=deadline_s,feedback=self.failures[-8:])
            self.fresh+=result['checked']
            if result['status']=='budget_pending':
                return result
            if result['status']=='rejected':
                self.failures.append(result['fraction'])
            self.memo[edge]=result
        return self.memo[edge]

    def receipt(self, child, deadline_s):
        if (child['profile_id']!=self.parent['profile_id'] or child['scenario_id']!=self.parent['scenario_id']
            or child.get('missing_connections') or child['robot_chains'].keys()!=self.parent['robot_chains'].keys()
            or _processes(child)!=_processes(self.parent)):
            raise ValueError('Tail refinement must preserve every dispensing motion and owner')
        rows=[];used={};inherited=0
        for r,k,t,path in _motions(child):
            if k!='process':
                labels=_tools(path)
                for i,edge in enumerate(_edges(r,path,self.groups)):
                    proof=self.check(edge,labels[i],deadline_s)
                    if proof['status']!='passed':
                        return None
                    if proof.get('parent'):
                        inherited+=1
                    else:
                        used[proof['edge_sha256']]=proof
            rows.append(dict(robot_id=r,kind=k,task_id=t,motion_path_id=motion_path_id(r,path),
                        status='passed',source=dict(schema='suffix_static/v1',source_sha256=self.sha)))
        return dict(schema='selected_execution_static_receipt/v1',status='complete',components=rows,
                    assignment_id=child['assignment_id'],execution_component_run_id=child['run_id'],
                    profile_id=child['profile_id'],source_receipt_sha256=self.sha,
                    physical_components_sha256=self.identity,unchanged_air_edges=inherited,
                    fresh_edges=list(used.values()),geometry_queries=self.fresh,
                    body_shifts_m=[0.,-.001,.001],thresholds_m=dict(body=.001,self=.001),
                    selected_bridge_path_ids=[],moving_peer_evidence_inherited=False)

