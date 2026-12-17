"""Connect the source-station motion candidates to the risk scheduler."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import itertools
import json
from math import ceil
from pathlib import Path

from kinematics import ROOT, load_arm, np
from search_modes import load, directions, supplementary_segments
from risk.geometry_certificates import StationOracle, UnarySample, build_geometry_problem
from risk.scheduler import parse_problem, solve


def sample_q(mode,time):
    for name in ('approach','dispense','exit'):
        phase=mode['phases'][name];t=np.array(phase['t_s']);q=np.array(phase['q'])
        if time <= t[-1]+1e-10 or name=='exit':
            return np.array([np.interp(time,t,q[:,k]) for k in range(7)]), name
        time-=t[-1]


def line_gap(point,points):
    start=points[:-1];vec=np.diff(points,axis=0)
    s=np.clip(np.einsum('ij,ij->i',point-start,vec)/np.maximum((vec**2).sum(axis=1),1e-12),0,1)
    return float(np.linalg.norm(point-start-s[:,None]*vec,axis=1).min())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',type=Path,default=ROOT/'station/route_search.json')
    p.add_argument('--required',nargs='+')
    p.add_argument('--output',type=Path,default=ROOT/'station/schedule_validation.json')
    p.add_argument('--queries',type=int,default=30000)
    p.add_argument('--scenario-shift-mm',type=float,default=1.)
    args=p.parse_args()
    results=json.loads(args.search.read_text(encoding='utf-8-sig'));source=load('source/source_station.json')
    sites={s['segment_id']:s for s in source['segments']};modes={};rows=[]
    required=args.required or list(dict.fromkeys(a['segment_id'] for a in results['attempts']))
    if any(x.startswith('SUPPLEMENTAL_') for x in required):sites.update({s['segment_id']:s for s in supplementary_segments()})
    for i,mode in enumerate(results['modes']):
        if mode['segment_id'] not in required:continue
        id=f"{mode['segment_id']}.{mode['robot_id']}.{i+1}";modes[id]=mode
        rows.append({'id':id,'seam_id':mode['segment_id'],'robot_id':mode['robot_id'],'route_index':i,**{
            n+'_s':mode['phases'][n]['t_s'][-1] for n in ('approach','exit')},
            'process_s':mode['phases']['dispense']['t_s'][-1]})
    delta=args.scenario_shift_mm*.001
    if not np.isfinite(delta) or delta<=0:raise ValueError('Expected positive finite scenario shift')
    scenarios={'nominal':np.zeros(3),'vehicle_y_positive':np.array([0,delta,0]),'vehicle_y_negative':np.array([0,-delta,0])}
    digest=hashlib.sha256()
    for path in (ROOT/'station/scene_manifest.json',ROOT/'cad/joint_model.json',ROOT/'cad/tool_mount.json',
                 ROOT/'station/park_config.json',ROOT/'station_config.json',args.search):digest.update(path.read_bytes())
    digest.update(str(delta).encode());tick=.1
    problem={'schema_version':1,'scene_id':'abb_source_'+digest.hexdigest()[:24],
             'tick_s':tick,'horizon_ticks':max(2,sum(ceil((c['approach_s']+c['process_s']+c['exit_s'])/tick) for c in rows)+2),
             'required_seams':required,'warning_distance_m':.010,
             'scenarios':{'nominal':'nominal','robust':list(scenarios)},'candidates':rows,'pair_certificates':[]}
    report={'scope':'sampled source geometry, hypothetical coherent vehicle translation, not a real collision probability',
            'source_search':args.search.name,'scenario_vehicle_translation_m':{s:d.tolist() for s,d in scenarios.items()}}
    if rows:
        from geometry import StationGeometry, _read_obj, _bvh, fcl
        g=StationGeometry.load();parks=load('station/park_config.json');parks=parks.get('robots',parks)
        parked={r:g.pose(load_arm(r),p['q']) for r,p in parks.items()}
        park_ok={r:g.clearance(pose,parked=[other for k,other in parked.items() if r!=k],self_check=False).distance_m>=.010+delta
                 and g.self_clearance(pose,cap_m=.002).distance_m>=.001 for r,pose in parked.items()}
        overlay=fcl.CollisionObject(_bvh(*_read_obj(ROOT.parent/source['assets']['glue_overlay']['path'])))
        sphere=fcl.Sphere(1e-5);request=fcl.DistanceRequest()
        arms={k:load_arm(v['robot_id'],v['tool_symbol']) for k,v in modes.items()}

        def fixed(k):
            m=modes[k];q=parks[m['robot_id']]['q']
            return all(park_ok.values()) and np.allclose(m['phases']['approach']['q'][0],q) and np.allclose(m['phases']['exit']['q'][-1],q)

        @lru_cache(maxsize=12000)
        def timed_pose(k,t):
            q,phase=sample_q(modes[k],t)
            return q,phase,g.pose(arms[k],q)

        @lru_cache(maxsize=12000)
        def unary_geometry(k,t):
            m=modes[k];q,phase,pose=timed_pose(k,t)
            ext=g.clearance(pose,parked=[o for r,o in parked.items() if r!=m['robot_id']],self_check=False).distance_m
            own=g.self_clearance(pose,cap_m=.002).distance_m
            return q,phase,ext,own>=.001

        def unary(k,s,t):
            m=modes[k];arm=arms[k];shift=scenarios[s];q,phase,ext,ok=unary_geometry(k,round(t,8))
            if phase=='dispense':
                nodes=sites[m['segment_id']];target=np.array([n['xyz_m'] for n in nodes['nodes']]);p,a,_=arm.process_point(q)
                axis=dict(directions(nodes))[m['orientation_hypothesis']];axis=axis/np.linalg.norm(axis)
                gap=line_gap(p-shift,target)
                pvc_ok=nodes.get('supplementary') or fcl.distance(overlay,fcl.CollisionObject(sphere,fcl.Transform(p-shift)),request,fcl.DistanceResult())+1e-5<=.003
                ok=ok and gap<=.0015 and a@axis>=np.cos(np.deg2rad(3.)) and pvc_ok
            return UnarySample(max(0.,ext-float(np.linalg.norm(shift))) if ok else 0.,bool(ok))

        @lru_cache(maxsize=15000)
        def pair_geometry(a,b,ta,tb):
            return g.pair_clearance(timed_pose(a,ta)[2],timed_pose(b,tb)[2]).distance_m

        def pair(a,b,scenario,ta,tb):
            return pair_geometry(a,b,round(ta,8),round(tb,8))

        requests={(a,b):[-2,2] for a,b in itertools.combinations(modes,2) if modes[a]['robot_id']!=modes[b]['robot_id']}
        problem,report['sampling']=build_geometry_problem(problem,StationOracle(fixed,unary,pair),
            requested_pair_offsets=requests,evidence_ref='source_station_geometry_samples',samples_per_tick=2,max_queries=args.queries)
    model=parse_problem(problem)
    report['problem']=problem
    report['results']={k:solve(model,mode=k,node_budget=100000) for k in ('nominal','robust')}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:r['status'] for k,r in report['results'].items()}))


if __name__=='__main__':main()
