"""Search whole source glue runs in the closed-window CAD model.

This search may reject every candidate. It must never label an IK-only, probe-
only or partially sampled configuration as a completed dispensing operation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kinematics import ROOT, load_arm, np, Rotation
from planning import connect, densify, edge_samples, stamp


def load(relative):
    return json.loads((ROOT/relative).read_text(encoding='utf-8-sig'))


def directions(segment):
    if 'explicit_spray_axis' in segment:
        return [('surface_ray',np.asarray(segment['explicit_spray_axis'],float))]
    node=segment['nodes'][0]
    w,x,y,z=node['orientation_wxyz']
    nominal=Rotation.from_quat([x,y,z,w]).apply([0,0,1])
    # RAPID tooldata are absent; evaluate explicitly named geometric variants.
    return [('rapid_tool_z',nominal),('negative_rapid_tool_z',-nominal),('vertical_down',np.array([0.,0.,-1.]))]


def seed_set(n):
    primary=np.deg2rad([[0,25,-35,0,40,0],[-90,35,-45,0,20,0],[90,35,-45,0,20,0],
        [-90,25,-30,90,35,0],[90,25,-30,-90,35,0],[0,0,0,0,0,0],[-60,60,-50,-90,-30,0],[60,60,-50,90,-30,0],
        [-45,0,61,0,20,80],[45,0,61,0,20,-80],[-55,0,63,90,40,-90],[55,0,63,-90,40,90]])
    return list(primary[:n])


def supplementary_segments():
    data=load('source/supplemental_window_seams.json')
    return [{'segment_id':s['seam_id'],'supplementary':True,'portal_id':s['portal_id'],
        'explicit_spray_axis':s['spray_axis_world_xyz'],'contains_move_inside_on_off':False,
        'nodes':[{'xyz_m':p['surface_xyz_m'],'tool_symbol':'ECCO_0_50_NEW','e1_m':0.} for p in s['samples']]}
        for s in data['seams']]


def solve_options(arm,xyz,axis,e1,seeds,safe,limit=3):
    output=[]
    for seed in seeds:
        found=arm.solve(xyz,axis,e1,seed)
        if found is None:continue
        config,quality=found
        if any(np.linalg.norm(config-old[0])<.035 for old in output):continue
        if not safe(config):continue
        output.append((config,quality))
        if len(output)>=limit:break
    return output


def process_run(arm,segment,e1,axis,seeds,safe,strip_gap):
    points=densify([node['xyz_m'] for node in segment['nodes']],step=.010)
    if any(strip_gap(p)>.003 for p in points):return None
    for q0,_ in solve_options(arm,points[0],axis,e1,seeds,safe):
        configs=[q0];worst_error=0.
        for point in points[1:]:
            solved=arm.solve(point,axis,e1,configs[-1])
            if solved is None:break
            q,info=solved
            if np.max(abs(q-configs[-1])[1:])>.38:break
            for probe in edge_samples(configs[-1],q)[1:]:
                p,_,_=arm.process_point(probe)
                start=points[len(configs)-1];vec=point-start
                weight=np.clip((p-start)@vec/max(vec@vec,1e-12),0,1)
                err=float(np.linalg.norm(p-(start+weight*vec)))
                worst_error=max(worst_error,err)
                if err>.0015 or strip_gap(p)>.003 or not safe(probe):break
            else:
                configs.append(q);continue
            break
        else:return configs,worst_error
    return None


def window_crossing(arm,configs,portal):
    centre=np.array(portal['centre_m']);normal=np.array(portal['normal_inward_xyz'])
    previous=None
    for a,b in zip(configs,configs[1:]):
        for q in edge_samples(a,b):
            p=arm.process_point(q)[2]  # physical outlet, not the virtual mark
            if previous is not None:
                before=(previous-centre)@normal;after=(p-centre)@normal
                if before<0<=after and after>before:
                    crossing=previous+(p-previous)*(-before/(after-before))
                    if np.linalg.norm(crossing-centre)<=.12:return crossing.tolist()
            previous=p
    return None


def mode_on_segment(geometry, source, segment, robot, arm, portal, cfg, parks, strip_gap, *, seeds, attempts, air_only=False, access='window'):
    park=np.array(parks[robot['robot_id']]['q'])
    parked=[geometry.pose(load_arm(r['robot_id']),parks[r['robot_id']]['q'])
            for r in source['robots'] if r['robot_id']!=robot['robot_id']]
    cache={};min_margin=cfg['warning_clearance_m']+.002
    def clearance(q):
        key=np.asarray(q).round(9).tobytes()
        if key not in cache:
            pose=geometry.pose(arm,q)
            ext=geometry.clearance(pose,parked=parked,self_check=False).distance_m
            own=geometry.self_clearance(pose,cap_m=.002).distance_m if ext>=min_margin else 0.
            cache[key]=(ext,own)
        return cache[key]
    def safe(q):
        ext,own=clearance(q)
        return ext>=min_margin and own>=.001
    bounds=np.vstack([arm.rail_bounds,arm.limits_rad]);detail={'safe_park':safe(park),'park_clearance_m':clearance(park),'process_candidates':0}
    if not detail['safe_park']:return None,detail
    center=np.array(portal['centre_m']);inward=np.array(portal['normal_inward_xyz'])
    port_e=float(np.clip((center[0]-arm.base_zero[0,3])/arm.rail_sign,*arm.rail_bounds))
    offsets=(0.,.2,-.2,.65,-.65,1.1,-1.1,1.45,-1.45) if access=='window' else (0.,.2,-.2)
    e1s=list(dict.fromkeys(round(float(np.clip(x,*arm.rail_bounds)),4)
            for x in [segment['nodes'][0]['e1_m'],*(port_e+offset for offset in offsets)]))
    seeds=seed_set(seeds)
    def finalize(phases,orientation,tcp_error,crossing):
        blocks={};verified=[]
        for name,points in phases:
            times,configs=stamp(arm,points,cfg,dispensing=name=='dispense')
            blocks[name]={'t_s':times.tolist(),'q':configs.tolist()}
            verified.extend(clearance(q) for a,b in zip(configs,configs[1:]) for q in edge_samples(a,b))
        return {'robot_id':robot['robot_id'],'segment_id':segment['segment_id'],
            'portal':portal['portal_id'] if crossing else None,'access':access,
            'tool_symbol':segment['nodes'][0]['tool_symbol'],'physical_outlet_crossing_m':crossing,
            'orientation_hypothesis':orientation,'sampled_clearance_lower_bound_m':min(x[0] for x in verified),
            'sampled_self_clearance_lower_bound_m':min(x[1] for x in verified),'maximum_process_lateral_error_m':tcp_error,
            'controller_qualification':False,'sampled_only':True,'phases':blocks}
    for e1 in e1s:
        for orientation,axis in directions(segment):
            result=process_run(arm,segment,e1,axis,seeds,safe,strip_gap)
            if result is None:continue
            process,tcp_error=result;detail['process_candidates']+=1
            if air_only:continue
            if access=='direct':
                shifted=park.copy();shifted[0]=e1
                rail=connect(park,shifted,safe,bounds,attempts=0)
                if rail is None:continue
                first=connect(shifted,process[0],safe,bounds,attempts=attempts,fixed_rail=True)
                if first is None:continue
                last=connect(process[-1],shifted,safe,bounds,attempts=attempts,fixed_rail=True)
                if last is None:continue
                phases=[('approach',rail+first[1:]),('dispense',process),('exit',last+rail[-2::-1])]
                return finalize(phases,orientation,tcp_error,None),detail
            via_candidates=[]
            for d in (axis,inward, .75*inward+np.array([0.,0.,-.65]), .75*inward+np.array([0.,0.,.65])):
                for q_out,_ in solve_options(arm,center-.20*inward,d,e1,[process[0],*seeds],safe,limit=2):
                    for q_in,_ in solve_options(arm,center+.15*inward,d,e1,[q_out,process[0],*seeds],safe,limit=2):
                        via=connect(q_out,q_in,safe,bounds,attempts=attempts,fixed_rail=True)
                        if via is not None and window_crossing(arm,via,portal):via_candidates.append((q_out,q_in,via))
            for q_out,q_in,via in via_candidates:
                # Rail moves occur in the parked configuration, not mid-window.
                shifted=park.copy();shifted[0]=e1
                approach0=connect(park,shifted,safe,bounds,attempts=0)
                approach1=connect(shifted,q_out,safe,bounds,attempts=attempts,fixed_rail=True)
                approach2=connect(q_in,process[0],safe,bounds,attempts=attempts,fixed_rail=True)
                if any(p is None for p in (approach0,approach1,approach2)):continue
                exit1=connect(process[-1],q_in,safe,bounds,attempts=attempts,fixed_rail=True)
                exit2=connect(q_out,shifted,safe,bounds,attempts=attempts,fixed_rail=True)
                if exit1 is None or exit2 is None:continue
                phases=[('approach',approach0+approach1[1:]+via[1:]+approach2[1:]),('dispense',process),
                        ('exit',exit1+via[-2::-1]+exit2[1:]+approach0[-2::-1])]
                return finalize(phases,orientation,tcp_error,window_crossing(arm,via,portal)),detail
    detail['checked_unique_configurations']=len(cache)
    return None,detail


def main():
    from geometry import StationGeometry, _read_obj, _bvh, fcl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segments',nargs='+',default=['G_R21_046','G_R22_021','G_R21_038','G_R11_003'])
    parser.add_argument('--seeds',type=int,default=6)
    parser.add_argument('--rrt-attempts',type=int,default=140)
    parser.add_argument('--access',choices=['window','direct'],default='window')
    parser.add_argument('--process-probe',action='store_true',help='Investigate process-only IK/clearance, no full admission')
    parser.add_argument('--output',type=Path,default=ROOT/'station/route_search.json')
    args=parser.parse_args()
    source=load('source/source_station.json');survey=load('source/window_portals.json');config=load('station_config.json')
    parking=load('station/park_config.json')
    parks=parking.get('robots',parking)
    path=ROOT.parent/source['assets']['glue_overlay']['path']
    overlay=fcl.CollisionObject(_bvh(*_read_obj(path)))
    sphere=fcl.Sphere(1e-5);request=fcl.DistanceRequest()
    def strip_gap(p):
        distance=fcl.distance(overlay,fcl.CollisionObject(sphere,fcl.Transform(np.array(p))),request,fcl.DistanceResult())
        return max(0.,distance+1e-5)
    stations={r['robot_id']:r for r in source['robots']}
    geometry=StationGeometry.load(); output={'scope':'source geometry and provisional mount; no physical engine qualification','attempts':[],'modes':[]}
    registry={s['segment_id']:s for s in source['segments']}
    if any(x.startswith('SUPPLEMENTAL_') for x in args.segments):registry.update({s['segment_id']:s for s in supplementary_segments()})
    for name in args.segments:
        segment=registry[name]
        mid=np.mean([n['xyz_m'] for n in segment['nodes']],axis=0)
        candidates=sorted(survey['portals'],key=lambda p:np.linalg.norm(mid-p['inside_point_m']))
        portal=next((p for p in candidates if p['portal_id']==segment.get('portal_id')),candidates[0]);side='1' if portal['centre_m'][1]<0 else '2'
        robot_id='R'+side+('1' if portal['portal_id'].startswith('rear') else '2')
        tool={n['tool_symbol'] for n in segment['nodes']}
        if len(tool)!=1 or segment['contains_move_inside_on_off']:
            mode,detail=None,{'reason':'mixed tool or intervening non-process motion'}
        else:
            arm=load_arm(robot_id,tool.pop())
            if segment.get('supplementary'):
                from schedule_station import line_gap
                points=np.array([n['xyz_m'] for n in segment['nodes']])
                alignment=lambda p:line_gap(p,points)
            else:alignment=strip_gap
            mode,detail=mode_on_segment(geometry,source,segment,stations[robot_id],arm,portal,config,parks,alignment,
                seeds=args.seeds,attempts=args.rrt_attempts,air_only=args.process_probe,access=args.access)
        row={'segment_id':name,'robot_id':robot_id,'portal':portal['portal_id'],'mode_found':mode is not None,**detail}
        output['attempts'].append(row)
        if mode:output['modes'].append(mode)
        args.output.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(row),flush=True)


if __name__=='__main__':main()
