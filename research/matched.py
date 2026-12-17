"""Paired simulation using source order and the same qualified single-arm strokes."""
import sys
from pathlib import Path
import glueplan
sys.path.insert(0, str(Path(glueplan.__file__).resolve().parent / "_training"))
from cold_station import Installation, read, save, export, glueplan
import os
import numpy as np
from dataclasses import replace
from transfers import circuit,route_transfers
from simultaneous import synchronize


def run(old,base,launch_step=None):
    from glueplan.solo_timing import air_duration
    from glueplan.station_fleet import pair_history
    from glueplan.wrist_reservation import _retime_trip
    work=old/'station/workspace'
    os.environ.update(ABB_READONLY_WORKSPACE=str(work.resolve()),
        ABB_STATION_MANIFEST=str((old/'station/runtime_asset_references.json').resolve()))
    engine=Path(glueplan.__file__).parent/'_engine/workspace'
    sys.path[:0]=[str(engine/'abb_planner_release/backend'),str(engine/'realistic_station_20261104')]
    from source_contract import configure_arm
    from kinematics import load_arm
    from static_screen import parts
    scene=work/'realistic_station_20261104'
    cfg=read(scene/'station_config.json')
    tasks={x['segment_id']:x for x in read(scene/'source/source_station.json')['segments']}
    a=Installation.__new__(Installation)
    a.regs=read(work/'abb_planner_release/backend/shared_rail_inputs/execution_robots.json')['robots']
    trips={r:{} for r in a.regs}
    progress=read(old/'progress.json')['static_pass']
    for path in sorted(old.glob('search-*.json')):
        for k,p in read(path)['trips'].items():
            r=tasks[k]['source_robot_id']
            if k in progress[r]:
                if k in trips[r] or not p['q7'][0]==a.regs[r]['initial_q7']:
                    raise ValueError('Need unique same-origin trips')
                trips[r][k]=p
    tools={e['tool']for v in trips.values()for p in v.values()for e in p['events']}
    tools.update(x['initial_tool_symbol'] for x in a.regs.values())
    a.arms={(r,t):replace(configure_arm(load_arm(r,t),r),
            rail_bounds=tuple(v['fixed_e1_interval_m']))for r,v in a.regs.items()for t in tools}
    a.physical={r:a.arms[r,v['initial_tool_symbol']]for r,v in a.regs.items()}
    a.speeds=np.r_[cfg['planning_rail_speed_limit_m_s'],np.deg2rad(cfg['planning_joint_speed_limits_deg_s'])]
    a.air=cfg['air_tcp_speed_limit_m_s']
    a.dry=air_duration(a.arms,a.speeds[0],a.speeds[1:],a.air,a.speed_ok,min_edge_s=.03)
    a.body=parts()
    a.pose,a.distance=pair_history(a.body,a.physical)
    modes={k:{} for k in ['source','endpoint','time']}
    for r,v in trips.items():
        if not v or len(set(tasks[k]['source_file']for k in v))!=1:
            raise ValueError('Need one nonempty source program per arm')
        timed={k:_retime_trip(v[k],r,a.arms,a.speeds,a.air,a.speed_ok,a.dry)for k in sorted(v)}
        ends={k:np.asarray([n['xyz_m'] for n in tasks[k]['nodes']]) for k in timed}
        names=[None,*timed]
        weights={(i,j):float(np.linalg.norm(ends[x][-1]-ends[y][0])) if i and j else 0.
                 for i,x in enumerate(names)for j,y in enumerate(names)if i!=j}
        for key,paths in modes.items():
            if key=='source':order=sorted(timed,key=lambda k:tasks[k]['line_start'])
            elif key=='endpoint':order=[names[j]for j in circuit(weights)[1:-1]]
            else:order=list(timed)
            path,meta=route_transfers([timed[k]for k in order],a.speeds,None,None,
                                      rounds=0,keep_order=key!='time')
            if key!='time' and meta['order']!=order:raise ValueError('Order changed')
            gaps=sum(np.linalg.norm(ends[x][-1]-ends[y][0])for x,y in zip(meta['order'],meta['order'][1:]))
            print(key,r,len(timed),round(path['time_s'][-1],3),round(gaps,4))
            paths[r]=path
    horizon=max(sum(p['time_s'][-1]for p in paths.values())for paths in modes.values())+1.
    for key,paths in modes.items():
        folder=base/key
        folder.mkdir(parents=True,exist_ok=False)
        save(folder/'chains.json',paths)
    for key,paths in modes.items():
        folder=base/key
        if launch_step is None:
            result=synchronize(paths,a.pose,a.distance,horizon=horizon,probe=(a.direct,a.separation),
                               notify=lambda row:print(key,row['round'],row['conflicts'][0]['pair']))
        else:
            from offsets import releases
            result=releases(paths,a.pose,a.distance,step_s=launch_step,subdivisions=round(launch_step/.3125),
                            probe=(a.direct,a.separation),notify=print)
        if result and result['report']['passed']:
            export(a,folder,result['paths'])
            save(folder/'clock.json',result)
            print(key,max(p['time_s'][-1]for p in result['paths'].values()),result['rounds'])
        else:print(key,'unresolved')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--launch-step',choices=(5.,2.5),type=float)
    args=parser.parse_args()
    run(args.study,args.destination,args.launch_step)
