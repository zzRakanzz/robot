"""Source-CAD forward kinematics and spatial sampling for a published clock."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from math import ceil, dist
import csv
import io
from heapq import merge
import json


SPACING_M = .005
DESCRIPTIONS = {'AIR_MOVE_START':'空行程开始','AIR_MOVE_END':'空行程结束',
    'MOTION_START':'开始运动','MOTION_END':'结束运动','DISPENSE_ON':'打开涂胶枪',
    'DISPENSE_START':'开始连续涂胶','DISPENSE_END':'结束连续涂胶','DISPENSE_OFF':'关闭涂胶枪',
    'WAIT_START':'开始等待','WAIT_END':'结束等待','NOZZLE_SELECT':'选择实体喷口',
    'TASK_COMPLETE':'胶路任务完成','EXECUTION_START':'开始执行','EXECUTION_END':'结束执行',
    'CONTACT':'发生接触','OPTIMIZATION_START':'开始避障优化','OPTIMIZATION_END':'结束避障优化'}


class SourceKinematics:
    def __init__(self, station):
        from kinematics import load_arm, np
        from source_contract import configure_arm
        self.np, self.load_arm, self.configure_arm = np, load_arm, configure_arm
        self.profile = station.scenario.profile
        self.arms, self.cache = {}, {}

    def arm(self, robot, tool):
        key = robot,tool
        if key not in self.arms:
            self.arms[key] = replace(self.configure_arm(self.load_arm(robot,tool),robot),
                                     rail_bounds=self.profile.rail_interval(robot))
        return self.arms[key]

    def point(self, robot, tool, q):
        key = robot,tool,tuple(q)
        if key not in self.cache:
            # Arm.process_point already adds exactly one 50 mm extension.
            point, axis, outlet = self.arm(robot,tool).process_point(q)
            self.cache[key] = tuple(v.tolist() for v in (point,axis,outlet))
        return self.cache[key]


def _interpolate(a, b, fraction):
    return [x+fraction*(y-x) for x,y in zip(a,b)]


class MotionSection:
    def __init__(self, robot, index, states, fk):
        self.robot, self.state, self.fk = robot,states[0],fk
        self.section_id = '%s:section:%05d'%(robot,index)
        self.tool = self.state['tool_symbol']
        self.times, self.poses, self.arc = [states[0]['time_s']],[states[0]['q7']],[0.]
        self.last_point = fk.point(robot,self.tool,self.poses[0])[0]
        self.rotation_only_nodes = []
        self.max_arc_flatness_error_m = 0.
        def add(t,q,point):
            self.times.append(t);self.poses.append(q)
            self.arc.append(self.arc[-1]+dist(self.last_point,point))
            self.last_point = point
        def refine(ta,qa,pa,tb,qb,pb,depth=0):
            tm=(ta+tb)/2;qm=_interpolate(qa,qb,.5)
            pm=fk.point(robot,self.tool,qm)[0]
            chord=dist(pa,pb);excess=dist(pa,pm)+dist(pm,pb)-chord
            if chord>.0025 or excess>.000001:
                if depth>=24:
                    raise ValueError('TCP arc subdivision limit reached: '+self.section_id)
                refine(ta,qa,pa,tm,qm,pm,depth+1)
                refine(tm,qm,pm,tb,qb,pb,depth+1)
            else:
                self.max_arc_flatness_error_m=max(self.max_arc_flatness_error_m,excess)
                # Keep the midpoint used to assess the arc, not only its chord.
                add(tm,qm,pm);add(tb,qb,pb)
        for a,b in zip(states,states[1:]):
            ta,tb=a['time_s'],b['time_s'];qa,qb=a['q7'],b['q7']
            if tb<=ta:
                continue
            if qa==qb:
                add(tb,qb,self.last_point)
                continue
            before=self.arc[-1]
            count=max(1,ceil(abs(qb[0]-qa[0])/.004),
                      *(ceil(abs(x-y)/.01) for x,y in zip(qa[1:],qb[1:])))
            for j in range(count):
                u0,u1=j/count,(j+1)/count
                q0,q1=_interpolate(qa,qb,u0),_interpolate(qa,qb,u1)
                t0,t1=ta+(tb-ta)*u0,ta+(tb-ta)*u1
                refine(t0,q0,fk.point(robot,self.tool,q0)[0],
                       t1,q1,fk.point(robot,self.tool,q1)[0])
            if self.arc[-1]-before<1e-8:
                self.rotation_only_nodes.append((tb,qb))

    def arc_at(self,t):
        i=bisect_right(self.times,t)-1
        if i<0:return 0.
        if i>=len(self.times)-1:return self.arc[-1]
        fraction=(t-self.times[i])/(self.times[i+1]-self.times[i])
        return self.arc[i]+fraction*(self.arc[i+1]-self.arc[i])

    def spatial_samples(self):
        yield self.times[0],self.poses[0],0.,'phase_start'
        distance=SPACING_M
        while distance<self.arc[-1]-1e-10:
            j=bisect_left(self.arc,distance)
            i=j-1
            fraction=(distance-self.arc[i])/(self.arc[j]-self.arc[i])
            yield (self.times[i]+fraction*(self.times[j]-self.times[i]),
                   _interpolate(self.poses[i],self.poses[j],fraction),distance,'tcp_arc_5mm')
            distance+=SPACING_M
        for t,q in self.rotation_only_nodes:
            yield t,q,self.arc_at(t),'rotation_without_tcp_translation'
        if len(self.times)>1:
            yield self.times[-1],self.poses[-1],self.arc[-1],'phase_end'


def _section_key(node):
    return (node.get('owner_id'),node['phase'],node['tool_symbol'],node['glue_on'],
            node.get('seam_id'),node.get('execution_attempt_id',1))


def execution_robot_ids(station,clock):
    """Require the whole current execution set, including idle holds, without editing proof."""
    from shared_route_common_time import expected_pair_checks
    robots=tuple(station.scenario.profile.robot_ids)
    expected_pair_checks(clock,robots)
    if set(station.robots)!=set(robots) or {node['robot_id']for node in clock['original_events']}!=set(robots):
        raise ValueError('Export robot/model/event scope differs from the current profile')
    return robots


class ExportGeometry:
    def __init__(self, station, clock):
        self.robot_ids=execution_robot_ids(station,clock)
        self.fk=SourceKinematics(station)
        self.sections={};self.sections_by_key=defaultdict(list);self.process_by_task=defaultdict(list)
        self.events=clock['original_events']
        for robot in self.robot_ids:
            nodes=sorted((n for n in self.events if n['robot_id']==robot),key=lambda n:(n['time_s'],n['sequence']))
            sections=[];working=[];key=None
            def flush():
                nonlocal working
                if len(working)>1:
                    section=MotionSection(robot,len(sections),working,self.fk)
                    sections.append(section)
                    self.sections_by_key[(robot,_section_key(working[0]))].append(section)
                    if working[0]['phase']=='process' and working[0]['glue_on']:
                        self.process_by_task[(robot,working[0].get('seam_id'),
                            working[0].get('execution_attempt_id',1))].append(section)
                working=[]
            # Each positive-time pair is the exact affine command interval.
            # Coincident state changes split sections without manufacturing time.
            for a,b in zip(nodes,nodes[1:]):
                if b['time_s']<=a['time_s']:
                    if _section_key(a)!=_section_key(b) or a.get('event_code') in ('WAIT_START','WAIT_END'):
                        flush();key=None
                    continue
                new_key=_section_key(a)
                if key!=new_key:
                    flush();working=[a];key=new_key
                elif not working:
                    working=[a]
                working.append(dict(a,time_s=b['time_s'],q7=b['q7']))
            flush()
            self.sections[robot]=sections

    def section_at(self, robot, state, t):
        candidates=self.sections_by_key.get((robot,_section_key(state)),[])
        for section in candidates:
            if section.times[0]-1e-10<=t<=section.times[-1]+1e-10:return section
        return None

    def progress(self, robot, state, t):
        sections=self.process_by_task.get((robot,state.get('seam_id'),state.get('execution_attempt_id',1)),[])
        if not sections:return '', '', ''
        length=sum(s.arc[-1] for s in sections)
        progress=sum(s.arc_at(t) for s in sections)
        return progress,(progress/length if length else 0.),length


FIELDS=['schema_version','sequence','time_s','row_type','robot_id','robot_model','seam_id',
    'motion_mode','phase','motion_segment_id','event_code','event_description_zh','outcome',
    'simulated_gun_on','is_welding','is_dispensing','tool_symbol','E1_m',*[f'J{i}_rad' for i in range(1,7)],
    'coordinate_frame','tcp_world_x_m','tcp_world_y_m','tcp_world_z_m',
    'nozzle_world_x_m','nozzle_world_y_m','nozzle_world_z_m',
    'spray_axis_world_x','spray_axis_world_y','spray_axis_world_z','virtual_extension_m',
    'section_path_distance_m','seam_progress_m','seam_progress_ratio','seam_length_m','progress_source',
    'sample_basis','state_timing_relation','requested_spacing_m','assignment_id','clock_assignment_id','plan_id','execution_attempt_id',
    'source_sequence','event_state_source','real_gun_io_observed']


def current_robot_definitions(station):
    from source_contract import frame_definitions
    frames=frame_definitions(station)
    profile=station.scenario.profile
    data=profile.to_dict();robots=profile.robot_ids
    if {row['robot_id']for row in frames['robots']}!=set(robots):
        raise ValueError('Export coordinate/tool definitions omit an execution robot')
    for row in frames['robots']:
        robot=row['robot_id']
        row['planning_e1_bounds_m']=list(profile.rail_interval(robot))
        row['runtime_park_q']=list(profile.initial_q7(robot))
        row['center_world_X_bounds_m']=data['robots'][robot]['center_world_X_bounds_m']
        row['rail_id']=data['robots'][robot]['shared_rail_id']
        row['planning_bounds_source']='current_independent_rail_profile'
    rail=frames['contract']['rail']
    rail.pop('planning_e1_bounds_m',None)
    rail['planning_e1_bounds_by_robot_m']={r:list(profile.rail_interval(r)) for r in robots}
    rail['active_profile_id']=profile.profile_id
    fk=SourceKinematics(station)
    return dict(schema_version=2,profile=data,execution_robot_ids=list(robots),execution_robots=station.source['robots'],
        source_robots=station.original_source['robots'],
        source_robots_scope='original RAPID task attribution only; execution instances, travel and initial states are defined by profile',
        joint_limits_rad={r:fk.arm(r,data['robots'][r]['source_initial_tool_symbol']).limits_rad.tolist() for r in robots},
        frame_and_tool_definitions=frames,coordinate_frame='vehicle_world',position_unit='m',joint_unit='rad',time_unit='s',
        virtual_tcp_definition='physical nozzle outlet + 0.05 m * selected actual spray axis',
        kinematic_model_source='source CAD joint_model.json and tool_mount.json with source_contract base transform',
        simulation_command_only=True,physical_execution_authorized=False,real_gun_io_observed=False)


def _ordered_samples(clock,record):
    """Dense clock times are increasing. Sort simultaneous commands only."""
    for row in clock['rows']:
        yield from sorted((record(row['time_s'],robot,state,'sample','dense_common_clock')
                           for robot,state in row['robots'].items()),key=_row_key)


def _row_key(r):
    priority=-1 if r['sample_basis']=='phase_end' else 0 if r['row_type']=='event' else 1
    return r['time_s'],priority,r['source_sequence'] if r['source_sequence']!='' else 0,r['robot_id']


def _write_tables(streams,robots,suffix,samples,events):
    # Keep global sequence numbers in the per-arm tables too. Format each
    # record once, including CSV quoting, embedded line breaks and CRLF.
    all_rows=streams['全部'+suffix]
    split={r:streams[r+suffix] for r in robots}
    line=io.StringIO(newline='')
    writer=csv.DictWriter(line,fieldnames=FIELDS)
    writer.writeheader()
    header='\ufeff'+line.getvalue()
    for output in (all_rows,*split.values()):
        output.write(header)
    count=0
    for count,row in enumerate(merge(samples,events,key=_row_key),1):
        line.seek(0)
        line.truncate()
        writer.writerow(dict(row,sequence=count))
        text=line.getvalue()
        all_rows.write(text)
        split[row['robot_id']].write(text)
    return count


class PathTables:
    """One set of simultaneously written files under the worker export directory."""
    def __init__(self,writer):
        self.write=writer



def export_current_paths(station,data,summary):
    clock=data['clock'];geometry=ExportGeometry(station,clock)
    robots=geometry.robot_ids
    execution_robots=station.robots
    def record(t,robot,state,kind,basis,code='',section=None,distance=None):
        gun,phase=state['glue_on'],state['phase']
        active=gun and phase=='process' and code not in ('DISPENSE_ON','DISPENSE_END')
        hold=phase=='hold' or code in ('AIR_MOVE_END','MOTION_END','WAIT_START','WAIT_END','DISPENSE_END',
            'DISPENSE_OFF','NOZZLE_SELECT','TASK_COMPLETE','EXECUTION_START','EXECUTION_END','DISPENSE_ON')
        point,axis,outlet=geometry.fk.point(robot,state['tool_symbol'],state['q7'])
        progress,ratio,length=geometry.progress(robot,state,t)
        section=section or geometry.section_at(robot,state,t)
        owner=data['owners'].get(state['owner_id'],{})
        model=execution_robots[robot]['model']
        return dict(schema_version=2,time_s=t,row_type=kind,robot_id=robot,robot_model=model,
            seam_id=state.get('seam_id',owner.get('task_id')),motion_mode='hold' if hold else ('dispense_move' if active else 'air_move'),
            phase=phase,motion_segment_id=section.section_id if section else '',event_code=code,
            event_description_zh=state.get('event_description_zh',DESCRIPTIONS.get(code,'')),
            outcome=state.get('outcome','completed' if code in ('DISPENSE_END','TASK_COMPLETE','EXECUTION_END') else ''),
            simulated_gun_on=gun,is_welding=False,is_dispensing=active,tool_symbol=state['tool_symbol'],
            E1_m=state['q7'][0],**{f'J{i}_rad':state['q7'][i] for i in range(1,7)},
            coordinate_frame='vehicle_world',**dict(zip(('tcp_world_x_m','tcp_world_y_m','tcp_world_z_m'),point)),
            **dict(zip(('nozzle_world_x_m','nozzle_world_y_m','nozzle_world_z_m'),outlet)),
            **dict(zip(('spray_axis_world_x','spray_axis_world_y','spray_axis_world_z'),axis)),virtual_extension_m=.05,
            section_path_distance_m=distance if distance is not None else section.arc_at(t) if section else '',
            seam_progress_m=progress,seam_progress_ratio=ratio,seam_length_m=length,
            progress_source='planned_virtual_tcp_arc' if length!='' else '',sample_basis=basis,
            state_timing_relation=('interval_end_before_coincident_events' if basis=='phase_end' else
                'explicit_transition' if kind=='event' else
                'interval_start_after_coincident_events' if basis=='phase_start' else 'command_time_state'),
            requested_spacing_m=SPACING_M if basis=='tcp_arc_5mm' else '',
            assignment_id=summary['allocation_assignment_id'],clock_assignment_id=summary['research_assignment_id'],plan_id=data['batch_id'],
            execution_attempt_id=state.get('execution_attempt_id',1),source_sequence=state.get('sequence',''),
            event_state_source='planned_common_clock',real_gun_io_observed=False)
    dense_suffix='_共同时间表.csv'
    spatial_suffix='_路径事件_5mm.csv'
    robot_info=current_robot_definitions(station)
    sampling=dict(schema_version=2,execution_robot_ids=list(robots),robot_count=len(robots),spacing_m=SPACING_M,arc_chord_limit_m=.0025,
        arc_midpoint_excess_tolerance_m=.000001,sampling_method='adaptive source-FK arc with affine q/time interpolation',
        boundaries_reset=['robot','task','owner','phase','tool','gun_state','wait','execution_attempt'],
        all_events_retained=True,all_phase_endpoints_retained=True,pure_rotation_original_nodes_retained=True,
        events_and_endpoints_may_have_zero_displacement=True,
        process_progress='accumulated commanded virtual-TCP arc within task and execution attempt',
        source_clock_sha256=clock['clock_sha256'],source_batch_id=data['batch_id'],
        command_interpolation=True,new_collision_queries=0,physical_observations=False)
    def write_paths(streams):
        events=[record(node['time_s'],node['robot_id'],node,'event','explicit_event',node.get('event_code','COMMAND_NODE'))
                for node in clock['original_events'] if node.get('event_code')!='PATH_SAMPLE']
        events.sort(key=_row_key)
        sampling['event_count']=len(events)
        sampling['dense_row_count']=_write_tables(streams,robots,dense_suffix,_ordered_samples(clock,record),events)
        spatial=[]
        for robot,sections in geometry.sections.items():
            for section in sections:
                for t,q,distance,basis in section.spatial_samples():
                    state=dict(section.state,q7=q)
                    spatial.append(record(t,robot,state,'endpoint' if basis.startswith('phase_') else 'sample',
                                          basis,section=section,distance=distance))
        spatial.sort(key=_row_key)
        sampling['spatial_row_count']=_write_tables(streams,robots,spatial_suffix,spatial,events)
        del spatial
        sampling['fk_unique_state_count']=len(geometry.fk.cache)
        for name,value in [('共同时间表',clock),('原始事件',clock['original_events']),
                           ('计算来源',data['binding']),('机器人与坐标工具定义',robot_info),('路径采样说明',sampling)]:
            json.dump(value,streams[name+'.json'],ensure_ascii=False,allow_nan=False)
        output=streams['原始共同时间采样.jsonl']
        for row in clock['rows']:
            output.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    tables=PathTables(write_paths)
    files=[dict(name=r+s,content=tables) for s in (dense_suffix,spatial_suffix)for r in ('全部',*robots)]
    files.extend(dict(name=n,content=tables)for n in ('共同时间表.json','原始事件.json','计算来源.json','机器人与坐标工具定义.json','路径采样说明.json','原始共同时间采样.jsonl'))

    files.append(dict(name='路径事件字段说明.md',content=FIELD_GUIDE))
    return dict(**summary,files=files,path_export_sampling=sampling)


FIELD_GUIDE='''schema_version=2。每臂文件按本批实际执行名册生成，包含未分配任务但在共同时间轴保持的机器人。

“共同时间表.csv”保留原密集共同时间采样并加入喷口、虚拟末端和进度；“路径事件_5mm.csv”按各运动段虚拟末端累计弧长每5 mm取样。原始共同时间表、原始事件和原始逐步采样JSONL同时保存。

所有事件及阶段端点独立保留，包括同时间、同位置事件；这些行不受5 mm去重规则约束。纯转动但虚拟末端不平移时保留原运动节点。等待、任务、喷口选择、开关胶及执行尝试边界分段，不跨边界插值。每段末尾不足5 mm仍保留终点。

time_s为同一仿真指令时间轴秒数；同一时间事件按源sequence顺序排列，不人为增加时间。source_sequence对应原事件；sequence为当前导出表的全局行序。row_type区分sample、event和endpoint，sample_basis说明5mm采样、密集原采样、强制端点或纯旋转节点。

state_timing_relation明确同刻阶段端点的状态含义：phase_end保留该运动段结束时、同刻事件发生前的状态，排列在同刻事件之前；phase_start为同刻事件后的新阶段状态。不会将结束前仍开胶的端点改写成此前已经关胶。

motion_mode为air_move（空行程）、dispense_move（连续涂胶）或hold（等待/停稳）；simulated_gun_on与is_dispensing分别描述仿真枪开关及连续涂胶阶段，is_welding恒为false。打开涂胶枪、开始涂胶、结束涂胶、关闭涂胶枪、任务完成分别保留。

E1_m为原程序外轴米数，J1_rad—J6_rad为六轴弧度。tcp_world_*_m是实体喷口沿选定实际喷射方向外延50 mm的虚拟末端；nozzle_world_*_m是实体喷口位置；spray_axis_world_*为喷射单位方向。仅外延一次，所有坐标由当前源CAD机器人和工具、基座定义正向计算，坐标系为车系原点对应的vehicle_world。

section_path_distance_m是本段虚拟末端累计数值弧长；seam_progress_m与seam_progress_ratio是本胶路、本执行尝试内实际指令虚拟末端弧长与比例；seam_length_m为该指令胶路总弧长，并非对原源胶路重新拟合后的长度。空行程阶段保留相关任务的进度，尚未加工为0，已结束为1。具体数值弧长细分精度见路径采样说明.json。

assignment_id绑定本次任务分配（allocation_assignment_id），clock_assignment_id保留共同时间内部的路线组合编号（research_assignment_id）；plan_id、execution_attempt_id绑定共同批次和执行尝试，motion_segment_id绑定分段。robot_model和机器人与坐标工具定义.json给出使用机器人、基座、独立轨域、工具及初始关节。

这些数据是已核验共同时间表的模拟指令及其正向计算结果，不是实机测量。event_state_source=planned_common_clock，real_gun_io_observed=false。原始JSON保留完整状态来源；5mm文件不替代原密集时间数据做速度、加速度等动态分析。
'''
