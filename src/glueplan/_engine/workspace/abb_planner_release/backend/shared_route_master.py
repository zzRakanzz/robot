"""HiGHS MILP master for checked whole modes on a SharedRailStationProfile.

The master chooses finite, supplied, checked edges; it generates no motion or
geometry receipt. Its parallel zero-start clocks still need a real common-time
shared-rail / six-pair gate. This module never returns a sealed VerifiedPlan.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import warnings

from shared_rail_station_profile import SharedRailStationProfile, ROBOTS
from whole_route_assignment import (CommandSegment, CheckedSegment, ProcessingMode,
    AirConnection, RobotTerminal, start_node, terminal_node)

SCHEMA='shared_route_master_result/v1'
SCOPE='finite_verified_whole_mode_directed_connection_MILP'


class MasterInputError(ValueError):pass
class MasterDependencyError(RuntimeError):pass
class _Stop(RuntimeError):pass


def _json(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
def _fp(x):return hashlib.sha256(_json(x)).hexdigest()
def _file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _real(x,label):
    if isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x):raise MasterInputError(label+': finite real required')
    return float(x)
def _name(x,label):
    if not isinstance(x,str) or not x:raise MasterInputError(label+': nonempty string required')
    return x
def _hash(x):
    if not isinstance(x,str) or len(x)!=64 or any(c not in '0123456789abcdef' for c in x):raise MasterInputError('SHA256 required')
    return x


def _diagnostic_number(x):
    if x is None:return None
    try:
        value=float(x)
        return value if math.isfinite(value) else None
    except (TypeError,ValueError):return None


def load_shared_profile_snapshot(path):
    """JSON-only immutable snapshot loading; creates no new geometry evidence."""
    value=json.loads(Path(path).read_text(encoding='utf-8-sig'));pid=value.pop('profile_id')
    if value.get('schema')!='shared_rail_station_profile/v1' or _fp(value)!=pid:raise MasterInputError('shared profile snapshot identity mismatch')
    module=importlib.import_module('shared_rail_station_profile')
    if value.get('module_sha256')!=_file_sha(module.__file__):raise MasterInputError('shared profile implementation changed')
    obj=object.__new__(SharedRailStationProfile)
    object.__setattr__(obj,'_payload',_json(value));object.__setattr__(obj,'profile_id',pid);return obj


def _live_binding(profile,modes,connections,terminals):
    return _fp(dict(profile=profile.to_dict(),code_sha256=_file_sha(__file__),
        modes=sorted((m.mode_id,m.task_id,m.robot_id,m.segment.commands.command_sha256,m.segment.receipt_sha256) for m in modes),
        connections=sorted((e.connection_id,e.robot_id,e.source,e.target,e.status,e.static_hold,
                            e.segment.commands.command_sha256 if e.segment else None,
                            e.segment.receipt_sha256 if e.segment else None) for e in connections),
        terminals=sorted((t.robot_id,t.q7,t.tool_symbol,t.static_hold.commands.command_sha256,t.static_hold.receipt_sha256) for t in terminals)))


@dataclass(frozen=True,slots=True,init=False)
class EvidenceCut:
    """Caller-provided proved failure; unresolved/budget reports are rejected."""
    _payload:bytes

    @classmethod
    def from_report(cls,report):
        r=json.loads(_json(dict(report)))
        if (r.get('schema')!='shared_route_proved_failure_cut/v1' or r.get('status')!='failed' or
                r.get('budget_exhausted',False) or r.get('lower_bound_only',False)):
            raise MasterInputError('only proved failure, never unknown/budget/low-LB evidence, can cut')
        if r.get('kind') not in ('mode','connection','fixed_clock_combination'):raise MasterInputError('unknown failure-cut kind')
        for k in ('profile_id','base_problem_id','source_verifier_sha256'):_hash(r.get(k))
        if not isinstance(r.get('raw_report'),dict) or not r['raw_report']:raise MasterInputError('original failure report required')
        evidence=r.get('failure_evidence_kind')
        if evidence=='confirmed_contact':
            if r.get('contact_confirmed') is not True or r.get('contact_api')!='original_surface_collide':
                raise MasterInputError('actual original surface contact evidence required')
        elif evidence=='upper_below_threshold':
            u=_real(r.get('upper_bound_m'),'upper bound');threshold=_real(r.get('threshold_m'),'threshold')
            if not 0<=u<threshold or r.get('upper_bound_semantics')!='conservative_upper_bound':
                raise MasterInputError('strict upper-bound violation required')
        elif evidence=='deterministic_inequality':
            lhs=_real(r.get('lhs'),'lhs');rhs=_real(r.get('rhs'),'rhs');relation=r.get('relation')
            if not (relation=='le' and lhs>rhs or relation=='ge' and lhs<rhs):raise MasterInputError('inequality is not proved violated')
        else:raise MasterInputError('unsupported failure evidence; a low clearance lower bound is insufficient')
        if r['kind'] in ('mode','connection'):
            _name(r.get('object_id'),'failed object');_hash(r.get('command_sha256'))
            if r.get('independent_of_other_choices') is not True:raise MasterInputError('conditional conflict requires a full fixed-clock combination cut')
        else:
            if r.get('clock_policy')!='all_chains_start_zero_no_added_wait':raise MasterInputError('combination clock scope required')
            for k in ('selection_sha256','command_clock_sha256'):_hash(r.get(k))
            if not isinstance(r.get('mode_ids'),list) or not isinstance(r.get('connection_ids'),list):
                raise MasterInputError('complete selected mode/connection lists required')
        obj=object.__new__(cls);object.__setattr__(obj,'_payload',_json(r));return obj

    def to_dict(self):return json.loads(self._payload)
    @property
    def cut_id(self):return hashlib.sha256(self._payload).hexdigest()


class _Clock:
    def __init__(self,clock,started,wall):
        self.clock=clock;self.started=_real(clock() if started is None else started,'started')
        self.wall=_real(wall,'wall_seconds')
        if self.wall<=0:raise MasterInputError('positive wall_seconds required')
        self.deadline=self.started+self.wall;self.last=self.started
        if not math.isfinite(self.deadline):raise MasterInputError('finite deadline required')
    def now(self):
        now=_real(self.clock(),'clock')
        if now<self.last:raise MasterInputError('clock must be monotonic and not precede started')
        self.last=now;return now
    def check(self,label):
        if self.now()>=self.deadline:raise _Stop('global_wall:'+label)
    def remaining(self):return self.deadline-self.now()


def _backend(dependency_dir):
    if dependency_dir is not None:
        path=Path(dependency_dir).resolve()
        if not (path/'scipy').is_dir():raise MasterDependencyError('existing scipy dependency directory required; nothing is installed automatically')
        if str(path) not in sys.path:sys.path.insert(0,str(path))
    try:
        import numpy as np
        import scipy
        from scipy.optimize import milp,Bounds,LinearConstraint
        from scipy.sparse import csc_matrix,vstack
    except ImportError as e:raise MasterDependencyError('scipy.optimize.milp is required; pass an existing scipy_dependency_dir') from e
    if dependency_dir is not None and not Path(scipy.__file__).resolve().is_relative_to(Path(dependency_dir).resolve()):
        raise MasterDependencyError('a different SciPy was already imported')
    module=importlib.import_module('scipy.optimize._milp')
    native=importlib.import_module('scipy.optimize._highspy._core')
    registration=dict(name='scipy.optimize.milp/HiGHS',scipy_version=scipy.__version__,numpy_version=np.__version__,
        scipy_path=str(Path(scipy.__file__).resolve()),milp_module_sha256=_file_sha(module.__file__),
        highs_native_path=str(Path(native.__file__).resolve()),highs_native_sha256=_file_sha(native.__file__))
    return np,milp,Bounds,LinearConstraint,csc_matrix,vstack,registration


def _problem(profile,task_ids,terminals,modes,connections,allowed,clock):
    if type(profile)is not SharedRailStationProfile:raise MasterInputError('SharedRailStationProfile required; old profile is not substituted')
    pd=profile.to_dict();pid=pd.pop('profile_id')
    if pd.get('schema')!='shared_rail_station_profile/v1' or _fp(pd)!=pid or pid!=profile.profile_id:raise MasterInputError('canonical shared profile mismatch')
    tasks=tuple(sorted(_name(t,'task') for t in task_ids))
    if len(set(tasks))!=len(tasks):raise MasterInputError('duplicate task')
    allowed=frozenset(_hash(x) for x in allowed)
    if not allowed:raise MasterInputError('explicit allowed source verifier SHA set required')
    ms,es,ts=tuple(modes),tuple(connections),tuple(terminals)
    if any(type(m)is not ProcessingMode for m in ms) or any(type(e)is not AirConnection for e in es):raise MasterInputError('typed modes and connections required')
    if len(ts)!=4 or any(type(t)is not RobotTerminal for t in ts) or {t.robot_id for t in ts}!=set(ROBOTS):raise MasterInputError('four fixed terminal/hold definitions required')
    by_mode={};by_terminal={t.robot_id:t for t in ts};segments={};scopes=set();excluded=[];task_references={}
    def bind(s,owner,robot,phase):
        clock.check('input_segment_binding')
        if type(s)is not CheckedSegment or type(s.commands)is not CommandSegment or s.commands.phase!=phase:raise MasterInputError('original checked '+phase+' segment required: '+owner)
        # Re-validate the existing caller receipt; do not create geometry facts.
        CheckedSegment.from_verified_receipt(s.commands,s.receipt())
        r=s.receipt()
        if (r['profile_id'],r['owner_id'],r['robot_id'])!=(pid,owner,robot) or r['source_verifier_sha256'] not in allowed:
            raise MasterInputError('source/profile/owner/robot verifier binding mismatch: '+owner)
        metric=profile.evaluate_commands(robot,s.commands.q7,s.commands.time_s,require_initial=False)
        segments[owner]=dict(segment=s,duration=s.commands.duration_s,rail_time=metric['rail_moving_time_s'])
        scopes.add(r['scene_scope_sha256'])
    for m in ms:
        _name(m.mode_id,'mode');_name(m.task_id,'task')
        if m.mode_id.startswith('@') or m.mode_id in by_mode or m.robot_id not in ROBOTS or m.task_id not in tasks:raise MasterInputError('mode identity/robot/task mismatch')
        bind(m.segment,m.mode_id,m.robot_id,'process');by_mode[m.mode_id]=m
        r=m.segment.receipt();u=r.get('source_u')
        if (r.get('task_id')!=m.task_id or r.get('complete_task_processing') is not True or
                not isinstance(u,list) or len(u)!=len(m.segment.commands.q7) or
                any(isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) or not 0<=x<=1 for x in u) or
                u[0]!=0 or u[-1]!=1 or any(b<a for a,b in zip(u,u[1:]))):
            raise MasterInputError('processing evidence must bind this whole task and ordered source_u from 0 to 1')
        revision=_hash(r.get('reference_revision'))
        if m.task_id in task_references and task_references[m.task_id]!=revision:raise MasterInputError('alternative modes disagree on fixed task reference')
        if r['raw_report'].get('reference_revision',revision)!=revision:raise MasterInputError('original report reference differs from task binding')
        task_references[m.task_id]=revision
    for t in ts:
        owner='@terminal_hold:'+t.robot_id;bind(t.static_hold,owner,t.robot_id,'hold');c=t.static_hold.commands
        if any(q!=t.q7 for q in c.q7) or any(tool!=t.tool_symbol for tool in c.tool_symbols):raise MasterInputError('terminal static hold does not match fixed state/tool')
    def endpoint(node,rid,outgoing):
        if node==start_node(rid) and outgoing:return profile.initial_q7(rid),pd['robots'][rid]['source_initial_tool_symbol']
        if node==terminal_node(rid) and not outgoing:return by_terminal[rid].q7,by_terminal[rid].tool_symbol
        m=by_mode.get(node)
        if m is None or m.robot_id!=rid:raise MasterInputError('edge must stay in the same robot start/mode/terminal graph')
        c=m.segment.commands
        return (c.q7[-1],c.tool_symbols[-1]) if outgoing else (c.q7[0],c.tool_symbols[0])
    by_edge={};all_edge_ids=set()
    for e in es:
        _name(e.connection_id,'connection')
        if (e.connection_id in all_edge_ids or e.connection_id in by_mode or e.connection_id.startswith('@') or
                e.robot_id not in ROBOTS or type(e.static_hold)is not bool):raise MasterInputError('connection identity/robot/static marker mismatch')
        all_edge_ids.add(e.connection_id)
        a,b=endpoint(e.source,e.robot_id,True),endpoint(e.target,e.robot_id,False)
        if e.status not in ('verified','unverified','unresolved','failed'):raise MasterInputError('unknown connection status')
        if e.status!='verified':
            if e.segment is not None:raise MasterInputError('unknown/failed connections cannot carry admitted edge evidence')
            excluded.append(dict(connection_id=e.connection_id,status=e.status));continue
        phase='hold' if e.static_hold else 'approach' if e.source==start_node(e.robot_id) else 'exit' if e.target==terminal_node(e.robot_id) else 'transfer'
        bind(e.segment,e.connection_id,e.robot_id,phase);c=e.segment.commands
        if (c.q7[0],c.tool_symbols[0])!=a or (c.q7[-1],c.tool_symbols[-1])!=b:raise MasterInputError('connection state/tool endpoint mismatch: '+e.connection_id)
        if e.source==start_node(e.robot_id) and e.target==terminal_node(e.robot_id):
            if not e.static_hold or a!=b:raise MasterInputError('idle robot requires an explicitly checked static hold edge')
        elif e.static_hold:raise MasterInputError('idle hold marker on a non-idle edge')
        by_edge[e.connection_id]=e
    if len(scopes)!=1:raise MasterInputError('all inputs must share one fixed single-arm scene scope')
    base_id=_fp(dict(profile_id=pid,task_ids=tasks,allowed_source_verifier_sha256=sorted(allowed),
        modes=sorted((m.mode_id,m.task_id,m.robot_id,m.segment.receipt_sha256) for m in ms),
        connections=sorted((e.connection_id,e.robot_id,e.source,e.target,e.status,e.segment.receipt_sha256 if e.segment else None,e.static_hold) for e in es),
        terminals=sorted((t.robot_id,t.q7,t.tool_symbol,t.static_hold.receipt_sha256) for t in ts),
        master_code_sha256=_file_sha(__file__)))
    return dict(profile=profile,pd=pd,pid=pid,tasks=tasks,modes=by_mode,edges=by_edge,terminals=by_terminal,
        segments=segments,scene=next(iter(scopes)),base_id=base_id,excluded=excluded,allowed=sorted(allowed),task_references=task_references,
        originals=(ms,es,ts),binding_sha256=_live_binding(profile,ms,es,ts))


def _decision(problem,mode_ids,edge_ids):
    modes=set(mode_ids);edges=set(edge_ids)
    if len(modes)!=len(mode_ids) or len(edges)!=len(edge_ids) or not modes<=set(problem['modes']) or not edges<=set(problem['edges']):
        raise MasterInputError('invalid selected mode/edge set')
    used_modes=set();used_edges=set();used_tasks=set();paths={}
    for robot in ROBOTS:
        node=start_node(robot);path=[];order=[];edge_order=[]
        while node!=terminal_node(robot):
            outgoing=[problem['edges'][eid] for eid in edges if problem['edges'][eid].robot_id==robot and problem['edges'][eid].source==node]
            if len(outgoing)!=1:raise MasterInputError('selected graph has no unique complete start/end chain')
            edge=outgoing[0]
            if edge.connection_id in used_edges:raise MasterInputError('selected subcycle')
            used_edges.add(edge.connection_id);edge_order.append(edge.connection_id);path.append(edge.connection_id);node=edge.target
            if node!=terminal_node(robot):
                if node not in modes or node in used_modes:raise MasterInputError('unselected/repeated processing mode')
                mode=problem['modes'][node]
                if mode.task_id in used_tasks:raise MasterInputError('whole task selected twice')
                used_modes.add(node);used_tasks.add(mode.task_id);order.append(node);path.append(node)
        elapsed=0.;tx=[]
        for owner in path:elapsed+=problem['segments'][owner]['duration'];tx.append(problem['segments'][owner]['rail_time'])
        if not math.isfinite(elapsed):raise MasterInputError('nonfinite chain time')
        paths[robot]=dict(owners=path,mode_ids=order,connection_ids=edge_order,duration=elapsed,TX=math.fsum(tx))
    if used_modes!=modes or used_edges!=edges:raise MasterInputError('disconnected selected modes/edges or subtour')
    return dict(mode_ids=sorted(modes),connection_ids=sorted(edges),task_ids=sorted(used_tasks),paths=paths,
                score=(-len(used_tasks),max(p['duration'] for p in paths.values()),math.fsum(p['TX'] for p in paths.values())))


def _commands(problem,decision):
    chains={};clock_payload={};cmax=decision['score'][1]
    for rid in ROBOTS:
        path=decision['paths'][rid];offset=0.;phases=[];nodes=[]
        for owner in path['owners']:
            s=problem['segments'][owner]['segment'];c=s.commands
            phases.append(dict(owner_id=owner,phase=c.phase,start_s=offset,end_s=offset+c.duration_s,
                original_commands=c.to_dict(),command_sha256=c.command_sha256,
                geometry_receipt_sha256=s.receipt_sha256,geometry_receipt=s.receipt()))
            for i,(q,t,tool,glue) in enumerate(zip(c.q7,c.time_s,c.tool_symbols,c.glue_on)):
                nodes.append(dict(time_s=offset+t,q7=list(q),tool_symbol=tool,glue_on=glue,
                    owner_id=owner,phase=c.phase,original_node_index=i))
            offset+=c.duration_s
        terminal=problem['terminals'][rid]
        hold=dict(from_s=offset,until_s=cmax,q7=list(terminal.q7),tool_symbol=terminal.tool_symbol,
                  geometry_receipt=terminal.static_hold.receipt(),constant_state_static_scene_extension=True)
        chains[rid]=dict(robot_id=rid,mode_ids=path['mode_ids'],task_ids=[problem['modes'][x].task_id for x in path['mode_ids']],
            connection_ids=path['connection_ids'],completion_time_s=offset,rail_moving_time_s=path['TX'],
            phases=phases,original_clock_nodes=nodes,terminal_hold=hold)
        clock_payload[rid]=dict(nodes=nodes,terminal_hold=dict(from_s=offset,until_s=cmax,q7=list(terminal.q7),tool_symbol=terminal.tool_symbol))
    return chains,_fp(clock_payload)


def _cut_constraints(problem,cuts,allowed_cuts):
    allowed=frozenset(_hash(x) for x in allowed_cuts);rows=[];records=[];seen=set()
    for cut in cuts:
        if type(cut)is not EvidenceCut:raise MasterInputError('typed EvidenceCut required')
        if cut.cut_id in seen:continue
        seen.add(cut.cut_id);r=cut.to_dict()
        if r['profile_id']!=problem['pid'] or r['base_problem_id']!=problem['base_id'] or r['source_verifier_sha256'] not in allowed:
            raise MasterInputError('failure cut profile/problem/producer binding mismatch')
        if r['kind']=='mode':
            obj=problem['modes'].get(r['object_id'])
            if obj is None or obj.segment.commands.command_sha256!=r['command_sha256']:raise MasterInputError('failed mode command mismatch')
            ids=[('mode',obj.mode_id)]
        elif r['kind']=='connection':
            obj=problem['edges'].get(r['object_id'])
            if obj is None or obj.segment.commands.command_sha256!=r['command_sha256']:raise MasterInputError('failed connection command mismatch')
            ids=[('edge',obj.connection_id)]
        else:
            d=_decision(problem,r['mode_ids'],r['connection_ids']);_,clock_hash=_commands(problem,d)
            selection=_fp(dict(mode_ids=d['mode_ids'],connection_ids=d['connection_ids']))
            if selection!=r['selection_sha256'] or clock_hash!=r['command_clock_sha256']:raise MasterInputError('full fixed-clock combination cut mismatch')
            ids=[('mode',m) for m in d['mode_ids']]+[('edge',e) for e in d['connection_ids']]
        rows.append((ids,len(ids)-1));records.append(dict(cut_id=cut.cut_id,report=r))
    return rows,records


def _incumbent(problem,decision):
    chains,clock_sha=_commands(problem,decision)
    result=dict(profile_id=problem['pid'],base_problem_id=problem['base_id'],
        selected_mode_ids=decision['mode_ids'],selected_connection_ids=decision['connection_ids'],
        covered_task_ids=decision['task_ids'],unresolved_task_ids=[t for t in problem['tasks'] if t not in decision['task_ids']],
        objectives=dict(covered_task_count=len(decision['task_ids']),Cmax_s=decision['score'][1],rail_moving_time_s=decision['score'][2]),
        robot_chains=chains,selection_sha256=_fp(dict(mode_ids=decision['mode_ids'],connection_ids=decision['connection_ids'])),
        command_clock_sha256=clock_sha,clock_policy='all_chains_start_zero_no_added_wait',
        complete_single_arm_chains=True,joint_verified=False,accepted=False,
        single_arm_scene_scope_sha256=problem['scene'],
        common_time_gate=dict(required=True,all_four_robots=True,all_six_pairs=True,shared_rail_order_gap_endpoints=True,
            minimum_pair_clearance_m=.007,maximum_period_s=.025,maximum_joint_step_rad=.01,maximum_rail_step_m=.004,
            include_all_original_nodes_and_glue_boundaries=True,include_terminal_holds_until_Cmax=True))
    result['assignment_id']=_fp(result);return result


def solve_shared_route_master(profile,task_ids,terminals,modes,connections,*,
        coverage_policy='maximize_coverage',cuts=(),allowed_source_verifier_sha256=(),
        allowed_cut_verifier_sha256=(),wall_seconds=30.,started=None,clock=time.perf_counter,
        scipy_dependency_dir=None,node_limit=None,return_reserve_s=.02,_test_solver=None):
    """Three MILPs: max coverage, fixed coverage min Cmax, fixed Cmax min TX.

    ``all_tasks_required`` enforces hard full coverage from the first solve.
    Solver timeouts never create edge evidence or convert unknown edges to zero
    cost. All returned discrete chains are independently reconstructed; a late
    native solution is diagnostic only, separate from the in-budget incumbent.
    """
    wall=_Clock(clock,started,wall_seconds);phases=[];best=None;best_decision=None;late=None
    registration=None;problem=None;cut_records=[];reason='not_started';model_stats={};optimal=False
    reserve=_real(return_reserve_s,'return reserve')
    if reserve<0:raise MasterInputError('nonnegative return reserve required')
    if coverage_policy not in ('maximize_coverage','all_tasks_required'):raise MasterInputError('unknown coverage policy')
    if node_limit is not None and (type(node_limit)is not int or node_limit<1):raise MasterInputError('positive node_limit required')
    try:
        problem=_problem(profile,task_ids,terminals,modes,connections,allowed_source_verifier_sha256,wall)
        cut_rows,cut_records=_cut_constraints(problem,tuple(cuts),allowed_cut_verifier_sha256);wall.check('before_scipy_import')
        np,native,Bounds,LinearConstraint,csc,vstack,registration=_backend(scipy_dependency_dir)
        wall.check('after_scipy_import');solver=native if _test_solver is None else _test_solver
        if _test_solver is not None:registration=dict(registration,injected_test_backend=True)
        mode_ids=sorted(problem['modes']);edge_ids=sorted(problem['edges']);nm,ne=len(mode_ids),len(edge_ids)
        zm={m:i for i,m in enumerate(mode_ids)};xe={e:nm+i for i,e in enumerate(edge_ids)}
        rank={m:nm+ne+i for i,m in enumerate(mode_ids)};C=2*nm+ne;nv=C+1
        rr=[];cc=[];vv=[];lower=[];upper=[]
        def row(coeff,lo=-math.inf,hi=math.inf):
            index=len(lower);lower.append(lo);upper.append(hi)
            for j,value in coeff.items():
                if value:rr.append(index);cc.append(j);vv.append(value)
        incoming={m:[] for m in mode_ids};outgoing={m:[] for m in mode_ids}
        for eid,e in problem['edges'].items():
            if e.target in incoming:incoming[e.target].append(eid)
            if e.source in outgoing:outgoing[e.source].append(eid)
        for task in problem['tasks']:
            row({zm[m.mode_id]:1 for m in problem['modes'].values() if m.task_id==task},1 if coverage_policy=='all_tasks_required' else 0,1)
        for m in mode_ids:
            row({**{xe[e]:1 for e in incoming[m]},zm[m]:-1},0,0)
            row({**{xe[e]:1 for e in outgoing[m]},zm[m]:-1},0,0)
            row({rank[m]:1,zm[m]:-1},0,math.inf)
            row({rank[m]:1,zm[m]:-nm},-math.inf,0)
        for robot in ROBOTS:
            row({xe[eid]:1 for eid,e in problem['edges'].items() if e.robot_id==robot and e.source==start_node(robot)},1,1)
            row({xe[eid]:1 for eid,e in problem['edges'].items() if e.robot_id==robot and e.target==terminal_node(robot)},1,1)
            coeff={C:1}
            for mid,m in problem['modes'].items():
                if m.robot_id==robot:coeff[zm[mid]]=-problem['segments'][mid]['duration']
            for eid,e in problem['edges'].items():
                if e.robot_id==robot:coeff[xe[eid]]=-problem['segments'][eid]['duration']
            row(coeff,0,math.inf)
        for eid,e in problem['edges'].items():
            if e.source in rank and e.target in rank:
                row({rank[e.target]:1,rank[e.source]:-1,xe[eid]:-(nm+1)},-nm,math.inf)
        def indices(items):return [zm[name] if kind=='mode' else xe[name] for kind,name in items]
        for items,limit in cut_rows:row({i:1 for i in indices(items)},-math.inf,limit)
        A=csc((vv,(rr,cc)),shape=(len(lower),nv),dtype=float);lb=np.asarray(lower);ub=np.asarray(upper)
        vl=np.zeros(nv);vu=np.ones(nv);integral=np.zeros(nv,dtype=int);integral[:nm+ne]=1
        for i in rank.values():vu[i]=nm
        horizon=math.fsum(s['duration'] for owner,s in problem['segments'].items() if not owner.startswith('@terminal_hold:'))
        if not math.isfinite(horizon):raise MasterInputError('finite total input duration required')
        vu[C]=math.nextafter(horizon+max(1.,abs(horizon)*1e-9),math.inf)
        model_stats=dict(tasks=len(problem['tasks']),modes=nm,verified_connections=ne,excluded_connections=len(problem['excluded']),
            variables=nv,binary_variables=nm+ne,constraints=A.shape[0],nonzeros=A.nnz,rank_subtour_elimination=True)
        def valid(decision):
            if coverage_policy=='all_tasks_required' and len(decision['task_ids'])!=len(problem['tasks']):return False
            for items,limit in cut_rows:
                if sum((name in decision['mode_ids'] if kind=='mode' else name in decision['connection_ids']) for kind,name in items)>limit:return False
            return True
        # A checked all-idle station is a valid partial incumbent only in max-cover mode.
        idle=[]
        for robot in ROBOTS:
            choices=[eid for eid,e in problem['edges'].items() if e.robot_id==robot and e.static_hold]
            if not choices:break
            idle.append(min(choices,key=lambda e:(problem['segments'][e]['duration'],problem['segments'][e]['rail_time'],e)))
        if len(idle)==4:
            candidate=_decision(problem,[],idle)
            if valid(candidate):
                wall.check('before_idle_incumbent');idle_value=_incumbent(problem,candidate)
                if wall.now()<wall.deadline:best_decision,best=candidate,idle_value
                else:late=idle_value
        wall.check('after_model_construction')
        objectives=[]
        cover=np.zeros(nv);cover[:nm]=-1;objectives.append(('maximize_coverage',cover))
        makespan=np.zeros(nv);makespan[C]=1;objectives.append(('minimize_Cmax',makespan))
        tx=np.zeros(nv)
        for mid in mode_ids:tx[zm[mid]]=problem['segments'][mid]['rail_time']
        for eid in edge_ids:tx[xe[eid]]=problem['segments'][eid]['rail_time']
        objectives.append(('minimize_TX',tx));all_optimal=True;fixed_cover=None;fixed_C=None
        for stage,cost in objectives:
            wall.check('before_'+stage);remaining=wall.remaining()-reserve
            if remaining<=0:raise _Stop('return_reserve_exhausted')
            options=dict(time_limit=remaining,mip_rel_gap=0.,presolve=True,disp=False,threads=1)
            if node_limit is not None:options['node_limit']=node_limit
            call_start=wall.now()
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always');answer=solver(cost,integrality=integral,
                    bounds=Bounds(vl,vu),constraints=LinearConstraint(A,lb,ub),options=dict(options))
            returned=wall.now();status=int(answer.status)
            nonfinite_diagnostics=[key for key in ('fun','mip_gap','mip_node_count')
                if getattr(answer,key,None) is not None and _diagnostic_number(getattr(answer,key)) is None]
            all_optimal &= status==0 and not nonfinite_diagnostics
            phase=dict(stage=stage,solver_status=status,message=str(answer.message),wall_s=returned-call_start,
                returned_before_deadline=returned<wall.deadline,options=options,warnings=[str(w.message) for w in captured],
                mip_gap=_diagnostic_number(getattr(answer,'mip_gap',None)),
                native_objective=_diagnostic_number(getattr(answer,'fun',None)),
                mip_node_count=_diagnostic_number(getattr(answer,'mip_node_count',None)),
                nonfinite_diagnostic_fields=nonfinite_diagnostics,
                incumbent_validated=False)
            phases.append(phase);x=getattr(answer,'x',None);decision=None
            if x is not None:
                x=np.asarray(x,float)
                if x.shape!=(nv,) or not np.isfinite(x).all():phase['veto']='nonfinite_or_malformed_native_vector'
                elif any(abs(value-round(value))>1e-6 or not -1e-6<=value<=1+1e-6 for value in x[:nm+ne]):phase['veto']='nonintegral_or_out_of_binary_domain_native_vector'
                else:
                    try:
                        decision=_decision(problem,[m for m in mode_ids if round(x[zm[m]])==1],[e for e in edge_ids if round(x[xe[e]])==1])
                        if not valid(decision):raise MasterInputError('coverage or evidence cut failed exact reconstruction')
                        if fixed_cover is not None and len(decision['task_ids'])!=fixed_cover:raise MasterInputError('fixed coverage violated')
                        if fixed_C is not None and decision['score'][1]>fixed_C:raise MasterInputError('stage3 actual canonical Cmax exceeds the fixed prior Cmax')
                        phase['incumbent_validated']=True;phase['actual_objectives']=dict(covered_task_count=len(decision['task_ids']),Cmax_s=decision['score'][1],rail_moving_time_s=decision['score'][2])
                    except MasterInputError as e:phase['veto']=str(e);decision=None;all_optimal=False
            if decision is not None:
                candidate=_incumbent(problem,decision)
                admitted=wall.now();phase['candidate_validation_elapsed_s']=admitted-wall.started
                phase['candidate_validated_before_deadline']=admitted<wall.deadline
                if admitted>=wall.deadline:late=candidate
                elif best_decision is None or decision['score']<best_decision['score']:
                    best_decision,best=decision,candidate
            wall.check('after_'+stage+'_receipt')
            if decision is None:reason='solver_no_valid_incumbent:'+stage;break
            if stage=='maximize_coverage':
                fixed_cover=len(decision['task_ids'])
                extra=csc(([1.]*nm,([0]*nm,list(range(nm)))),shape=(1,nv))
                A=vstack([A,extra],format='csc');lb=np.r_[lb,float(fixed_cover)];ub=np.r_[ub,float(fixed_cover)]
            elif stage=='minimize_Cmax':
                # Exact post-validation uses actual retained original-clock sums,
                # not a solver C variable allowed a small feasibility residual.
                fixed_C=best_decision['score'][1];vu[C]=fixed_C
            reason='three_stage_MILP_completed'
        optimal=len(phases)==3 and all_optimal and all(p['incumbent_validated'] for p in phases)
    except _Stop as e:reason=str(e);optimal=False
    input_stable=True;vetoed=None
    if problem is not None:
        input_stable=_live_binding(profile,*problem['originals'])==problem['binding_sha256']
        if not input_stable:
            vetoed=best;best=None;optimal=False;reason='input_or_implementation_binding_changed'
    if problem is None:
        output=dict(schema=SCHEMA,solver_scope=SCOPE,profile_id=getattr(profile,'profile_id',None),
            status='budget_exhausted_during_input_binding',incumbent=None,late_solver_incumbent=None,
            optimality_proven=False,joint_verified=False,accepted=False,termination_reason=reason,
            elapsed_s=wall.now()-wall.started,stages=phases,new_geometry_queries=0)
    else:
        output=dict(schema=SCHEMA,solver_scope=SCOPE,profile_id=problem['pid'],base_problem_id=problem['base_id'],
            problem_id=_fp(dict(base=problem['base_id'],coverage_policy=coverage_policy,cuts=[r['cut_id'] for r in cut_records])),
            status='master_candidate_not_joint_verified' if best is not None else 'no_verified_station_incumbent',
            incumbent=best,late_solver_incumbent=late,coverage_policy=coverage_policy,
            all_requested_tasks_covered=best is not None and not best['unresolved_task_ids'],
            unresolved_task_ids=best['unresolved_task_ids'] if best else list(problem['tasks']),
            optimality_proven=optimal,optimality_scope='HiGHS MILP tolerances on supplied fixed-clock graph; independently reconstructed whole discrete chains',
            objective_order=['maximize_coverage','fixed_coverage_minimize_Cmax','fixed_Cmax_minimize_TX'],
            joint_verified=False,accepted=False,physical_execution_authorized=False,
            shared_rail_common_time_gate_pending=True,termination_reason=reason,
            stages=phases,backend=registration,model=model_stats,feedback_cuts=cut_records,
            excluded_unknown_or_failed_connections=problem['excluded'],
            allowed_source_verifier_sha256=problem['allowed'],new_geometry_queries=0,
            task_reference_revisions=problem['task_references'],
            input_binding_rechecked_at_return=input_stable,input_binding_sha256=problem['binding_sha256'],
            vetoed_incumbent=vetoed,
            module_sha256=_file_sha(__file__),elapsed_s=wall.now()-wall.started)
    # All hashing/command request assembly remains inside the caller's wall.
    output['result_sha256']=_fp(output);output['elapsed_s']=wall.now()-wall.started
    output['within_wall_budget']=output['elapsed_s']<wall.wall
    if not output['within_wall_budget']:output['status']='budget_exhausted';output['optimality_proven']=False
    output['result_sha256']=_fp({k:v for k,v in output.items() if k!='result_sha256'})
    finished=wall.now()
    if finished>=wall.deadline:
        output.update(status='budget_exhausted',optimality_proven=False,within_wall_budget=False,
                      elapsed_s=finished-wall.started,final_seal_deadline_veto=True)
        output['result_sha256']=_fp({k:v for k,v in output.items() if k!='result_sha256'})
    return output


def make_common_time_request(result,profile):
    value=json.loads(_json(dict(result)));expected=value.pop('result_sha256',None)
    if expected!=_fp(value) or value.get('schema')!=SCHEMA:raise MasterInputError('master result changed')
    if type(profile)is not SharedRailStationProfile or value['profile_id']!=profile.profile_id:raise MasterInputError('current shared profile mismatch')
    pd=profile.to_dict();pid=pd.pop('profile_id')
    if pid!=profile.profile_id or _fp(pd)!=pid:raise MasterInputError('current profile payload changed')
    candidate=value.get('incumbent')
    if not candidate:raise MasterInputError('no verified four-chain candidate')
    unsigned=dict(candidate);aid=unsigned.pop('assignment_id')
    if _fp(unsigned)!=aid or set(candidate['robot_chains'])!=set(ROBOTS):raise MasterInputError('whole-chain identity changed')
    request=dict(schema='shared_route_master_common_time_request/v1',profile_id=profile.profile_id,
        assignment_id=aid,base_problem_id=value['base_problem_id'],assignment=candidate,shared_profile=profile.to_dict(),
        all_requested_tasks_covered=value['all_requested_tasks_covered'],master_returned_within_budget=value['within_wall_budget'],
        joint_verified=False,accepted=False,requirements=candidate['common_time_gate'])
    request['request_sha256']=_fp(request);return request
