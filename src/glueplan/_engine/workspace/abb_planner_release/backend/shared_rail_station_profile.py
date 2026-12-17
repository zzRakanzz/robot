"""Independent per-robot travel domains and source E1 conversion.

Travel limits describe the carriage centre; the robot BASE footprint is not
subtracted from them. Robot interference is handled by trajectory geometry,
not by a fictitious common rail or carriage-order constraint.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Mapping
from source_station_profile import SourceStationProfile, _rigid_inverse

ROBOTS = ("R11", "R12", "R21", "R22")
SIDES = {"left": ("R12", "R11"), "right": ("R22", "R21")}
SCHEMA = "fixed_abb_execution_rail_profile/v2"
SOURCE_BASE_OBJ_SHA256 = '2ac4a5fec1d8171b7b23f44f822bd317c6c96622099bfa7aac63dde89f2eb481'


class SharedRailProfileError(ValueError):
    pass


def _json(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def _sha(x):
    return hashlib.sha256(x).hexdigest()


def _num(x, label):
    if isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x):
        raise SharedRailProfileError(f"{label}: finite real required")
    return float(x)


def _vec(x, n, label):
    if isinstance(x, (str, bytes, Mapping)):
        raise SharedRailProfileError(f"{label}: {n} entries required")
    try:
        result = tuple(_num(v, label) for v in x)
    except TypeError as exc:
        raise SharedRailProfileError(f"{label}: {n} entries required") from exc
    if len(result) != n:
        raise SharedRailProfileError(f"{label}: {n} entries required")
    return result


def _read(path):
    raw = Path(path).read_bytes()
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise SharedRailProfileError("duplicate JSON key")
            d[k] = v
        return d
    value = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(SharedRailProfileError("nonfinite JSON")))
    if not isinstance(value, dict):
        raise SharedRailProfileError("JSON object required")
    return value, _sha(raw)


def _rigid(value):
    matrix = tuple(_vec(row, 4, "rigid matrix") for row in value)
    if len(matrix) != 4 or matrix[3] != (0., 0., 0., 1.):
        raise SharedRailProfileError("proper homogeneous matrix required")
    for i in range(3):
        for j in range(3):
            if not math.isclose(math.fsum(matrix[k][i]*matrix[k][j] for k in range(3)),
                                float(i == j), rel_tol=0, abs_tol=1e-12):
                raise SharedRailProfileError("proper rigid rotation required")
    a, b, c = (row[:3] for row in matrix[:3])
    det = a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
    if not math.isclose(det, 1., rel_tol=0, abs_tol=1e-12):
        raise SharedRailProfileError("reflection not allowed")
    return matrix


def _floor_float(exact):
    value=float(exact)
    return math.nextafter(value,-math.inf) if Fraction(value)>exact else value


def _ceil_float(exact):
    value=float(exact)
    return math.nextafter(value,math.inf) if Fraction(value)<exact else value


@dataclass(frozen=True, slots=True, init=False)
class SharedRailStationProfile:
    _payload: bytes
    profile_id: str

    @classmethod
    def from_workspace(cls, workspace, *, paper_root=None, **kwargs):
        root = Path(workspace)
        paper = Path(paper_root) if paper_root is not None else root/'publication_workbench/20261121/conference_paper'
        return cls.from_files(
            source_profile_json=paper/'results/source_station_profile_pure_v002/profile.json',
            base_cad_manifest=root/'realistic_station_20261104/cad/manifest.json',
            base_obj=root/'realistic_station_20261104/cad/meshes/BASE.obj', **kwargs)

    @classmethod
    def from_files(cls, *, source_profile_json, base_cad_manifest, base_obj,
                   execution_robots_json, joint_model_json, tool_mount_json, bound_guard_m=1e-9):
        guard = _num(bound_guard_m, "bound guard")
        if guard <= 0:
            raise SharedRailProfileError("positive numerical guard required")
        paths = dict(source_profile_json=Path(source_profile_json), base_cad_manifest=Path(base_cad_manifest),
                     base_obj=Path(base_obj), execution_robots_json=Path(execution_robots_json),
                     joint_model_json=Path(joint_model_json),tool_mount_json=Path(tool_mount_json))
        source = SourceStationProfile.from_profile_file(paths['source_profile_json']).to_dict()
        source_sha = _sha(paths['source_profile_json'].read_bytes())
        source_id = source.pop('profile_id')
        registered_source = source['schema'] == 'registered_station_source/v1'
        source_robots = {} if registered_source else source['robots']
        if registered_source:
            bounds = source['vehicle_bounds_m']
            body = (bounds[0][0], bounds[1][0])
            vehicle_length = body[1] - body[0]
            world_from_workpiece = _rigid(source['world_from_workpiece_m'])
            frame_convention = 'Explicit registered world_from_base_zero; CAD and task XYZ share the registered world frame'
            rail_convention = 'world translation = zero-world translation + E1_m * e1_world_displacement_per_m'
            orientation_mapping = 'XYZ tasks impose no unregistered source RAPID orientation mapping'
        else:
            body = _vec(source['raw_vehicle_X_union_m'], 2, 'raw body X bounds')
            vehicle_length = source['raw_vehicle_X_length_m']
            world_from_workpiece = ((1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(0.,0.,0.,1.))
            frame_convention = source['frame_convention']
            rail_convention = source['rail_coordinate_convention']
            orientation_mapping = source['source_cartesian_orientation_mapping_to_arm_tool']
        execution,execution_sha=_read(paths['execution_robots_json'])
        model,model_sha=_read(paths['joint_model_json']);mount,mount_sha=_read(paths['tool_mount_json'])
        robot_ids=execution['robot_ids'];definitions=execution['robots']
        if (execution.get('schema')!='fixed_abb_execution_robots/v1'or execution.get('axis_count')!=7
                or execution.get('model_reference')!='fixed_ABB_IRB4400_L10_253'
                or model.get('model')!='ABB IRB4400 L10-253 source assembly'
                or execution.get('robot_model_name')!=model['model']or len(model['joints'])!=6
                or not isinstance(robot_ids,list)or not robot_ids
                or len(robot_ids)!=len(set(robot_ids))or set(robot_ids)!=set(definitions)
                or any(not isinstance(r,str)or not r or any(not(c.isalnum()or c in '_-')for c in r)for r in robot_ids)):
            raise SharedRailProfileError('Explicit fixed-ABB execution robot set required')
        if not registered_source:
            if execution['source_task_reference']['source_profile_id'] != source_id:
                raise SharedRailProfileError('Source task evidence reference changed')
            if source['source_world_origin_shift_m'] != [0.,0.,0.]:
                raise SharedRailProfileError('Current source profile requires identity workpiece/world coordinates')
        endpoint_status=execution['rail_endpoint_status']
        if (not isinstance(endpoint_status,dict)or not isinstance(endpoint_status['status'],str)
                or not endpoint_status['status']or type(endpoint_status['user_confirmed_hard_endpoints'])is not bool
                or endpoint_status['user_confirmed_hard_endpoints']is True
                    and not endpoint_status['physical_hard_endpoint_evidence']):
            raise SharedRailProfileError('Explicit endpoint status and evidence for a site-confirmed claim required')
        travel_domains_source=execution['travel_domains_source']
        if not isinstance(travel_domains_source,str)or not travel_domains_source:
            raise SharedRailProfileError('Explicit travel-domain source required')
        manifest, manifest_sha = _read(paths['base_cad_manifest'])
        part = manifest['components']['BASE']
        raw = paths['base_obj'].read_bytes(); obj_sha = _sha(raw)
        if obj_sha != part['sha256'] or obj_sha != SOURCE_BASE_OBJ_SHA256 or manifest['source_units'] != 'mm':
            raise SharedRailProfileError("BASE asset identity / units mismatch")
        if _rigid(part['placement_4x4']) != ((1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(0.,0.,0.,1.)):
            raise SharedRailProfileError("this source BASE must retain its baked identity placement")
        lo = [math.inf]*3; hi = [-math.inf]*3; count = 0
        for line in raw.decode('utf-8-sig').splitlines():
            tokens = line.split()
            if tokens and tokens[0] == 'v':
                if len(tokens) < 4:
                    raise SharedRailProfileError("invalid BASE OBJ vertex")
                v = _vec(tuple(float(x) for x in tokens[1:4]), 3, "BASE vertex")
                count += 1
                for i, x in enumerate(v):lo[i]=min(lo[i],x);hi[i]=max(hi[i],x)
        if count != part['mesh_vertices'] or count == 0:
            raise SharedRailProfileError("BASE full vertex count mismatch")
        exact = _vec(part['exact_bbox_mm'], 6, 'BASE exact bounds')
        if any(exact[i]>exact[i+3] for i in range(3)):
            raise SharedRailProfileError('invalid exact BASE bounds')
        bbox = [(min(lo[i], exact[i])/1000, max(hi[i], exact[i+3])/1000) for i in range(3)]
        if any(a > b for a, b in bbox):
            raise SharedRailProfileError("invalid BASE bounds")
        domains={r:_vec(definitions[r]['fixed_e1_interval_m'],2,'fixed execution E1 travel')for r in robot_ids}
        rail_ids={r:definitions[r]['rail_id']for r in robot_ids}
        if (len(set(rail_ids.values()))!=len(robot_ids)
                or any(not isinstance(k,str)or not k for k in rail_ids.values())
                or any(a>=b for a,b in domains.values())):
            raise SharedRailProfileError('One explicit independent positive domain and rail per execution robot required')
        notes={r:definitions[r].get('initial_reference_note')for r in robot_ids}
        robots = {}
        for rid in robot_ids:
            definition=definitions[rid]
            if definition['robot_id']!=rid or definition['model_reference']!=execution['model_reference']:
                raise SharedRailProfileError('Execution model/robot identity mismatch')
            reference=definition.get('source_reference_robot_id')
            if reference is not None and reference not in source_robots:
                raise SharedRailProfileError('Unknown source-reference robot; use explicit null when no RAPID source applies')
            # Source records are provenance, not a second set of live poses.
            old={}
            frame=_rigid(definition['world_from_base_zero_m']);inverse=_rigid(_rigid_inverse(frame))
            tool=definition['initial_tool_symbol']
            if tool not in mount['variants']:
                raise SharedRailProfileError('Initial physical F2 outlet is not registered')
            old.update(world_from_base_zero_m=[list(v)for v in frame],
                base_zero_from_workpiece_m=[list(v)for v in inverse],
                e1_world_displacement_per_m=definition['e1_world_displacement_per_m'],
                initial_q7=definition['initial_q7'],source_initial_tool_symbol=tool,
                initial_E1_origin=definition.get('initial_E1_origin','explicit_registered_initial_q7'),
                initial_six_joint_origin=definition.get('initial_six_joint_origin','explicit_registered_initial_q7'))
            product = [[math.fsum(frame[i][k]*inverse[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
            if any(not math.isclose(product[i][j], float(i == j), rel_tol=0, abs_tol=1e-12)
                   for i in range(4) for j in range(4)):
                raise SharedRailProfileError("source rigid inverse roundtrip mismatch")
            axis = _vec(old['e1_world_displacement_per_m'], 3, 'E1 world displacement')
            if axis[1:]!=(0.,0.)or abs(axis[0])!=1.:
                raise SharedRailProfileError('Current ABB rail must be explicitly world +X or -X')
            values = [math.fsum(frame[0][i]*v[i] for i in range(3)) for v in itertools.product(*bbox)]
            base_offsets = (math.nextafter(min(values)-guard, -math.inf), math.nextafter(max(values)+guard, math.inf))
            offsets = base_offsets
            e_bounds = domains[rid]
            zx = frame[0][3]
            # E1 is the registered input. Round its derived world envelope
            # outwards so exact affine endpoint checks retain both endpoints.
            endpoints=[Fraction(zx)+Fraction(axis[0])*Fraction(v)for v in e_bounds]
            center_bounds=(_floor_float(min(endpoints)),_ceil_float(max(endpoints)))
            q=_vec(old['initial_q7'],7,'explicit execution initial q7')
            limits=[tuple(math.radians(v)for v in joint['limits_deg'])for joint in model['joints']]
            if any(not lo<=value<=hi for value,(lo,hi)in zip(q[1:],limits,strict=True)):
                raise SharedRailProfileError('Explicit initial joints exceed the fixed ABB model bounds')
            if not e_bounds[0] <= q[0] <= e_bounds[1]:
                raise SharedRailProfileError('source first resolved E1 is outside the registered fixed travel')
            robots[rid] = dict(old, fixed_rail_interval_m=list(e_bounds), rail_bounds_e1_m=list(e_bounds),
                center_world_X_bounds_m=list(center_bounds), base_footprint_world_X_offsets_m=list(base_offsets),
                occupied_world_X_offsets_m=list(offsets), footprint_half_length_m=(offsets[1]-offsets[0])/2,
                footprint_midpoint_offset_m=(offsets[0]+offsets[1])/2,
                source_reference_robot_id=reference,
                source_reference_initial_q7=(list(source_robots[reference]['initial_q7'])if reference is not None else None),
                source_reference_first_E1_m=(source_robots[reference]['initial_q7'][0]if reference is not None else None),
                initial_E1_origin=old['initial_E1_origin'],
                initial_reference_note=notes[rid],rail_group=definition['rail_group'],
                vehicle_side=definition['vehicle_side'],rail_region=definition['rail_region'],
                individual_research_travel_length_m=e_bounds[1]-e_bounds[0])
        rails = {}
        for rid,row in robots.items():
            frame=row['world_from_base_zero_m']; rail_id=rail_ids[rid]
            bounds=row['center_world_X_bounds_m']
            q=list(row['initial_q7'])
            row['initial_q7']=q
            row['initial_world_X_m']=frame[0][3]+row['e1_world_displacement_per_m'][0]*q[0]
            initial=[list(v)for v in frame]
            for i in range(3):initial[i][3]+=row['e1_world_displacement_per_m'][i]*q[0]
            row['initial_world_from_base_m']=initial;row['shared_rail_id']=rail_id
            row['rail_id']=rail_id
            row['travel_boundary_semantics']='carriage_center_no_BASE_deduction'
            rails[rail_id]=dict(world_X_interval_m=list(bounds),world_length_m=bounds[1]-bounds[0],
                world_start_xyz_m=[bounds[0],frame[1][3],frame[2][3]],
                world_end_xyz_m=[bounds[1],frame[1][3],frame[2][3]],
                members_low_to_high_X=[rid],robot_id=rid,independent=True,
                vehicle_side=row['vehicle_side'],travel_boundary_semantics=row['travel_boundary_semantics'],
                travel_domains_source=travel_domains_source,
                rail_centerline_scope='fixed carriage-centre travel; physical hard endpoints not measured')
        gaps={};groups=execution['rail_groups'];registered=[]
        for group_id,group in groups.items():
            members=group['rail_ids'];registered.extend(members)
            actual={rail_ids[r]for r in robot_ids if definitions[r]['rail_group']==group_id}
            if len(members)!=len(set(members))or set(members)!=actual:
                raise SharedRailProfileError('Explicit rail-group membership differs from execution instances')
            for index,rule in enumerate(group['disconnected_intervals']):
                low,high=rule['lower_world_X_rail'],rule['upper_world_X_rail']
                if low==high or low not in actual or high not in actual:
                    raise SharedRailProfileError('Declared disconnection must reference distinct rails in its explicit group')
                minimum=_num(rule['minimum_gap_m'],'minimum disconnected gap')
                start=rails[low]['world_X_interval_m'][1];end=rails[high]['world_X_interval_m'][0]
                if minimum<0 or end-start<=minimum:
                    raise SharedRailProfileError('Explicit disconnected rail intervals overlap or violate the required gap')
                gaps[group_id+':'+str(index)]=dict(world_X_interval_m=[start,end],width_m=end-start,
                    required_minimum_m=minimum,adjacent_rails=[low,high],rail_group=group_id)
        if len(registered)!=len(set(registered))or set(registered)!=set(rail_ids.values()):
            raise SharedRailProfileError('Each independent rail requires exactly one explicit rail group')
        payload=dict(schema=SCHEMA,source_profile_id=source_id,robot_ids=robot_ids,robots=robots,rails=rails,
            rail_topology='explicit_independent_rail_domains_and_registered_disconnections',rail_parameters_fixed_for_whole_batch=True,
            rail_groups=groups,disconnected_gaps=gaps,
            rail_intervals_may_translate_with_tasks=False,raw_vehicle_X_union_m=list(body),
            raw_vehicle_X_length_m=vehicle_length,
            travel_domains_source=travel_domains_source,physical_rail_length_measured=False,
            rail_endpoint_status=endpoint_status,world_from_workpiece_m=[list(v)for v in world_from_workpiece],
            workpiece_frame_scope='explicit_registered_world_frame'if registered_source else'identity_required_by_source_station_profile_v2',
            frame_convention=frame_convention,rail_coordinate_convention=rail_convention,
            source_evidence_sha256=dict(source['source_evidence_sha256'],source_profile_json=source_sha,
                base_cad_manifest=manifest_sha,base_obj=obj_sha,execution_robots_json=execution_sha,
                joint_model_json=model_sha,tool_mount_json=mount_sha),
            base_asset=dict(vertex_count=count,obj_sha256=obj_sha,mesh_bbox_mm=[lo,hi],
                exact_CAD_bbox_mm=list(exact),union_bbox_m=[list(v) for v in bbox],
                source_product=part.get('source_product'),unmeshed_cad_faces=part.get('unmeshed_cad_faces')),
            model_assumptions=dict(occupied_footprint='BASE projection retained only as geometry metadata, not deducted from travel',
                carriage_dimensions_measured=False,central_gap_width_measured=False,
                travel_limits_apply_to_carriage_center=True,common_rail_order_constraint=False,
                robot_interference_requires_geometric_planning=True,
                numerical_bound_guard_m=guard,rail_structure_CAD_available=False),
            initial_reference=dict(E1_source='explicit_execution_input_with_per_robot_provenance',
                six_joint_source='explicit_execution_input_with_per_robot_provenance',
                task_distribution_used_for_physical_placement=False,
                unknown_preceding_source_jointtarget_by_robot=notes),
            rail_velocity_epsilon_m_s=source['rail_velocity_epsilon_m_s'],
            source_cartesian_orientation_mapping_to_arm_tool=orientation_mapping,
            geometry_qualified=False,joint_geometry_verified=False,
            requires_new_initial_body_self_three_offsets_and_all_robot_pair_validation=True,
            execution_configuration_sha256=execution_sha,source_task_robot_ids=list(source_robots),
            controller_home_observed=False,
            rail_structure_collision_geometry_included=False,module_sha256=_sha(Path(__file__).read_bytes()))
        obj=object.__new__(cls);canonical=_json(payload)
        object.__setattr__(obj,'_payload',canonical);object.__setattr__(obj,'profile_id',_sha(canonical))
        return obj

    def reuse_equivalent_construction(self, path, expected_profile_id):
        """Consume a signed legacy construction only if every semantic field agrees."""
        value, raw_sha = _read(path); payload = dict(value)
        declared = payload.pop('profile_id', None)
        current = self.to_dict(); current.pop('profile_id')
        same = (payload.get('schema') == SCHEMA and declared == expected_profile_id
                and _sha(_json(payload)) == declared
                and {k:v for k,v in payload.items() if k != 'module_sha256'} ==
                    {k:v for k,v in current.items() if k != 'module_sha256'})
        origin = dict(existing_construction_reused=same, cached_profile_file_sha256=raw_sha,
            semantic_fields_equal_except_construction_module=same,
            current_consumer_module_sha256=_sha(Path(__file__).read_bytes()))
        if not same:
            return self, origin
        original = object.__new__(type(self))
        object.__setattr__(original, '_payload', _json(payload))
        object.__setattr__(original, 'profile_id', declared)
        origin['original_construction_module_sha256'] = payload['module_sha256']
        return original, origin

    @property
    def robot_ids(self):
        return tuple(json.loads(self._payload)['robot_ids'])

    def to_dict(self):
        d=json.loads(self._payload);d['profile_id']=self.profile_id;return d

    def _robot(self,rid):
        if rid not in self.robot_ids:raise SharedRailProfileError('unknown execution robot')
        return json.loads(self._payload)['robots'][rid]

    def initial_q7(self,rid):return tuple(self._robot(rid)['initial_q7'])
    def rail_interval(self,rid):return tuple(self._robot(rid)['fixed_rail_interval_m'])

    def assert_fixed_rail_interval(self,rid,interval_m):
        if _vec(interval_m,2,'requested E1 bounds')!=self.rail_interval(rid):
            raise SharedRailProfileError('task-dependent E1 recentering or resizing is forbidden')

    def _commands(self,q7,time_s):
        rows=tuple(_vec(q,7,'command q7') for q in q7);ts=tuple(_num(t,'command time') for t in time_s)
        if not rows or len(rows)!=len(ts) or ts[0]!=0:
            raise SharedRailProfileError('nonempty matching whole-command arrays starting at t=0 required')
        for i in range(len(ts)-1):
            if ts[i+1]<ts[i] or (ts[i+1]==ts[i] and rows[i+1]!=rows[i]):
                raise SharedRailProfileError('changed q7 requires strictly increasing time')
        return rows,ts

    def _metrics(self,rid,rows,ts):
        eps=json.loads(self._payload)['rail_velocity_epsilon_m_s'];dist=[];moving=[]
        for i in range(len(rows)-1):
            dt=ts[i+1]-ts[i];de=abs(rows[i+1][0]-rows[i][0]);dist.append(de)
            speed=de/dt if dt else 0.
            if not math.isfinite(speed):raise SharedRailProfileError('nonfinite segment speed')
            if speed>eps:moving.append(dt)
        return dict(robot_id=rid,total_rail_distance_m=math.fsum(dist),rail_moving_time_s=math.fsum(moving),
            given_instruction_elapsed_s=ts[-1],q7=[list(q) for q in rows],time_s=list(ts),
            physical_execution_observed=False,geometry_verified=False)

    def evaluate_commands(self,rid,q7,time_s,*,require_initial=True,required_terminal_q7=None):
        if type(require_initial)is not bool:raise SharedRailProfileError('require_initial must be bool')
        robot=self._robot(rid);rows,ts=self._commands(q7,time_s)
        if require_initial and rows[0]!=tuple(robot['initial_q7']):raise SharedRailProfileError('registered shared initial q7 mismatch')
        bounds=robot['fixed_rail_interval_m']
        if any(not bounds[0]<=q[0]<=bounds[1] for q in rows):raise SharedRailProfileError('E1 outside fixed shared bounds')
        if required_terminal_q7 is not None and rows[-1]!=_vec(required_terminal_q7,7,'terminal q7'):
            raise SharedRailProfileError('explicit terminal q7 mismatch')
        return dict(self._metrics(rid,rows,ts),profile_id=self.profile_id)

    def check_initials(self):
        return self.check_trajectories({r:dict(q7=[self.initial_q7(r)],time_s=[0.]) for r in self.robot_ids})

    def check_trajectories(self,commands_by_robot,*,require_initial=True):
        """Check each robot's fixed carriage-centre domain over linear segments.

        Independent rails have no shared-carriage order or footprint-gap rule.
        All robot-to-robot interference remains a geometric planning constraint.
        """
        if type(require_initial)is not bool or set(commands_by_robot)!=set(self.robot_ids):
            raise SharedRailProfileError('all four explicit command arrays and bool require_initial required')
        d=json.loads(self._payload);prepared={};times=set();violations=[];metrics={}
        for rid in self.robot_ids:
            item=commands_by_robot[rid];rows,ts=self._commands(item['q7'],item['time_s']);prepared[rid]=(rows,ts);times.update(ts)
            metrics[rid]=self._metrics(rid,rows,ts)
            if require_initial and rows[0]!=tuple(d['robots'][rid]['initial_q7']):
                violations.append(dict(kind='fixed_initial_mismatch',robot_id=rid,time_s=0.))
        common=sorted(times)
        def state_at(rid,t):
            rows,ts=prepared[rid]
            i=bisect_right(ts,t)-1
            if i>=len(rows)-1:return rows[-1]
            a=(t-ts[i])/(ts[i+1]-ts[i])
            return tuple(x+a*(y-x) for x,y in zip(rows[i],rows[i+1]))
        def exact_e1(rid,t):
            rows,ts=prepared[rid];i=bisect_right(ts,t)-1
            if i>=len(rows)-1:return Fraction(rows[-1][0])
            a=(Fraction(t)-Fraction(ts[i]))/(Fraction(ts[i+1])-Fraction(ts[i]))
            return Fraction(rows[i][0])+a*(Fraction(rows[i+1][0])-Fraction(rows[i][0]))
        state_rows=[]
        for t in common:
            centers={};exact_centers={};states={}
            for rid in self.robot_ids:
                q=state_at(rid,t);states[rid]=list(q);row=d['robots'][rid];zero=row['world_from_base_zero_m'][0][3]
                e=exact_e1(rid,t);x=Fraction(zero)+Fraction(row['e1_world_displacement_per_m'][0])*e
                exact_centers[rid]=x;centers[rid]=float(x)
                states[rid][0]=float(e)
                e_lo,e_hi=row['fixed_rail_interval_m']
                if not Fraction(e_lo)<=e<=Fraction(e_hi):violations.append(dict(kind='fixed_E1_bounds',robot_id=rid,time_s=t,E1_m=float(e)))
                xlo,xhi=map(Fraction,row['center_world_X_bounds_m'])
                if not xlo<=x<=xhi:
                    violations.append(dict(kind='independent_travel_domain',robot_id=rid,time_s=t,center_world_X_m=float(x)))
            state_rows.append(dict(time_s=t,q7_by_robot=states,center_world_X_m=centers))
        result=dict(schema='shared_rail_piecewise_linear_constraint_check/v1',profile_id=self.profile_id,
            kinematic_shared_rail_constraints_passed=not violations,violations=violations,
            rail_topology=d['rail_topology'],common_time_s=common,common_states=state_rows,
            all_original_time_boundaries_included=True,all_four_robots_explicit=True,
            endpoint_extrema_proof='individual carriage-centre bounds are affine on each original interval; extrema occur at endpoints',
            constraint_arithmetic='exact rational evaluation of registered E1, base positions and time coordinates',
            terminal_hold_until_Cmax=True,Cmax_s=common[-1],per_robot_metrics=metrics,
            total_rail_distance_m=math.fsum(x['total_rail_distance_m'] for x in metrics.values()),
            total_rail_moving_time_s=math.fsum(x['rail_moving_time_s'] for x in metrics.values()),
            original_q7_and_clocks_retained=True,joint_geometry_verified=False,geometry_verified=False,
            physical_execution_observed=False,model_assumptions=d['model_assumptions'])
        result['check_sha256']=_sha(_json(result));return result


def load_shared_rail_station_profile(workspace,**kwargs):
    return SharedRailStationProfile.from_workspace(workspace,**kwargs)
