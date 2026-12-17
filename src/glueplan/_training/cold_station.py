"""Cold ZIP experiment with one registered ABB installation per Python process."""
import csv
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import glueplan
from station_learning import Learning,Coordination
import numpy as np


def read(file):
    return json.loads(file.read_bytes())


def save(file,data):
    temp=file.with_suffix('.writing')
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,
                    default=lambda x:x.tolist()),encoding='utf-8')
    temp.replace(file)


def hold(reg,end=1.):
    q=reg['initial_q7']
    return dict(q7=[q,q],time_s=[0.,end],events=[
        dict(start=0.,end=end,task=None,tool=None,phase='hold')])


class Installation:
    def __init__(self, source, folder):
        station=glueplan.import_station(source,extract_to=folder/'station')
        if station.backend!='abb_station':
            raise ValueError('Expected a registered ABB station')
        self.identity=station.identity
        os.environ.update(ABB_READONLY_WORKSPACE=str(station.workspace),
                          ABB_STATION_MANIFEST=str(station.root/'runtime_asset_references.json'))
        engine=Path(glueplan.__file__).parent/'_engine/workspace'
        sys.path[:0]=[str(engine/'abb_planner_release/backend'),
                      str(engine/'realistic_station_20261104')]
        from source_contract import configure_arm,load_contract
        from rail_adaptation import rail_layout
        from kinematics import load_arm
        from static_screen import Static, parts
        from glueplan.station_fleet import pair_history,eligible_owners
        from glueplan._engine.workspace.abb_planner_release.backend.cross_side_constraint import resolve_policy
        from glueplan.solo_timing import air_duration
        from dataclasses import replace
        scene=station.workspace/'realistic_station_20261104'
        backend=station.workspace/'abb_planner_release/backend'
        self.regs=read(backend/'shared_rail_inputs/execution_robots.json')['robots']
        self.layout=rail_layout(self.regs,load_contract()['rail']['site_travel_m'])
        save(folder/'rail_layout.json',self.layout)
        segments=read(scene/'source/source_station.json')['segments']
        self.cfg=cfg=read(scene/'station_config.json')
        self.deferred=read(backend/'paper_algorithm_inputs/scene_task_policy.json')['deferred_task_ids']
        curves={v['segment_id']:[n['xyz_m']for n in v['nodes']]for v in segments}
        if len(curves)!=len(segments):
            raise ValueError('Repeated source identifiers')
        self.curves={k:v for k,v in curves.items() if k not in self.deferred}
        tools=sorted({n['tool_symbol']for v in segments for n in v['nodes'] if n.get('tool_symbol')}
                      | {v['initial_tool_symbol'] for v in self.regs.values()})
        self.arms={(r,t):replace(configure_arm(load_arm(r,t),r),
                       rail_bounds=tuple(reg['fixed_e1_interval_m']))
                   for r,reg in self.regs.items() for t in tools}
        self.physical={r:self.arms[r,v['initial_tool_symbol']]for r,v in self.regs.items()}
        self.allowed=eligible_owners(self.curves,{r:m.base_zero[:3,3].tolist()
                                     for r,m in self.physical.items()},resolve_policy())
        self.speeds=np.r_[cfg['planning_rail_speed_limit_m_s'],
                          np.deg2rad(cfg['planning_joint_speed_limits_deg_s'])]
        self.air=cfg['air_tcp_speed_limit_m_s']
        self.dry=air_duration(self.arms,self.speeds[0],self.speeds[1:],
                              self.air,self.speed_ok,min_edge_s=.03)
        self.body=parts()
        self.static=Static(self.body)
        self.samples=[e.V for name,e in self.static.models]
        self.pose,self.distance=pair_history(self.body,self.physical)
        for r,reg in self.regs.items():
            q=np.asarray(reg['initial_q7'])
            low,high=self.physical[r].axis_bounds.T
            if not ((low<=q)&(q<=high)).all() or self.clear(r,reg['initial_tool_symbol'],q)<.001:
                raise ValueError('Invalid initial pose for '+r)
        from glueplan.fleet_repair import check_peers
        self.initial=check_peers({r:hold(v)for r,v in self.regs.items()},self.pose,self.distance)
        if not self.initial['passed']:
            raise ValueError('Initial inter-arm interference')

    def clear(self,r,t,q):
        m=self.arms[r,t]
        if self.static.reason(m,q,margin=.0012) is None:return .0012
        return .001 if self.static.reason(m,q)is None else -1.

    def speed_ok(self,r,t,x,y,dt,limit):
        from retained_air_timing import qualify_retained_air_segment
        return qualify_retained_air_segment(self.arms[r,t],x,y,dt,robot_id=r,
                tool_symbol=t,rail_speed_m_s=self.speeds[0],
                joint_speed_limits_rad_s=self.speeds[1:],air_tcp_speed_limit_m_s=limit,
                budget_available=lambda:True)['certified']

    @lru_cache(24000)
    def edge(self,r,t,x,y,on):
        from curve_mode_planner import _air_edge_durations
        limit=self.cfg['dispense_tcp_speed_limit_m_s'] if on else self.air
        a,b=np.asarray(x),np.asarray(y)
        dt=float(_air_edge_durations([a,b],self.arms[r,t],self.speeds[1:],
                                     self.speeds[0],limit)[0])
        if not self.speed_ok(r,t,a,b,dt,limit):
            raise ValueError('Velocity bound not satisfied')
        return dt

    def direct(self,r,q):
        return self.body.pose(self.physical[r],q)

    def separation(self,x,y):
        return self.body.pair_clearance(x,y).distance_m


def groups(a):
    """Assign a search priority to each eligible arm, never a fixed task owner."""
    from aperture import side_openings
    openings={}
    for r,m in a.physical.items():
        win,plane=side_openings(m,a.samples)
        if len(win):
            lo,hi=sorted(m.base_zero[0,3]+m.rail_sign*m.axis_bounds[0])
            openings[r]=(sorted(win,key=lambda w:w[0]),plane,lo,hi)
    choices={}
    for k,curve in a.curves.items():
        x,y,_=np.mean(curve,axis=0)
        ranked=[]
        for r in sorted(a.allowed[k]):
            if r not in openings:continue
            wins,plane,lo,hi=openings[r]
            if x<wins[0][0]:
                i,d,e=0,-1,1
            elif x>wins[-1][0]:
                i,d,e=len(wins)-1,1,1
            else:
                i=max(range(len(wins)),key=lambda j:wins[j][2])
                d,e=1,-1
                if hi<wins[i][0] and lo<=wins[0][0]<=hi:
                    i,e=0,1
            cross=a.physical[r].base_zero[1,3]*y<0
            delta=max(lo-wins[i][0],wins[i][0]-hi,0.)
            ranked.append(((not cross,delta,abs(x-(lo+hi)/2),r),(r,i,d,e)))
        choices[k]=[v for _,v in sorted(ranked)]
    return openings,choices


def prepare(a,folder,log):
    from rail_adaptation import observe,adapt
    openings,choices=groups(a)
    rows=observe(a,openings,choices)
    stats,model=adapt(rows,choices,a.learning)
    save(folder/'observations.json',list(rows.values()))
    save(folder/'learning.json',stats)
    log('learning',stats)
    return openings,choices


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checkpoint(folder,state,learning,start):
    # Commit weights, sample history and route file hashes at the same boundary.
    state['elapsed_s']=state['previous_s']+perf_counter()-start
    state['learning']={k:getattr(learning,k) for k in
                       ('models','cache','revisions','pending','observed','stats','start')}
    save(folder/'checkpoint.json',state)


def restore(folder,config):
    if (folder/'summary.json').exists():
        raise ValueError('Completed job: use a new folder')
    state=read(folder/'checkpoint.json')
    if state['config']!=config:raise ValueError('Different job configuration')
    for name,expected in state['files'].items():
        if Path(name).name!=name or digest(folder/name)!=expected:
            raise ValueError('Checkpoint file changed: '+name)
    state['previous_s']=state['elapsed_s']
    return state


def reload_learning(learning,values):
    learning.models={head:{k:np.asarray(v) for k,v in params.items()}
                     for head,params in values['models'].items()}
    learning.cache={head:[(np.asarray(x),y)for x,y in samples]
                    for head,samples in values['cache'].items()}
    for k in ('revisions','pending','observed','stats','start'):
        setattr(learning,k,values[k])


def solve(a,folder,log,*,passes=1,state=None,start=None):
    from window_batch import recover_window_group
    if state and 'search.json' in state['files']:
        saved=read(folder/'search.json')
        openings=saved['openings']
        choices={k:list(map(tuple,v)) for k,v in saved['choices'].items()}
    else:
        openings,choices=prepare(a,folder,log)
        save(folder/'search.json',dict(openings=openings,choices=choices))
        if state:
            for key in ('learning.json','observations.json','search.json'):
                state['files'][key]=digest(folder/key)
            checkpoint(folder,state,a.learning,start)
    found={r:{} for r in a.regs}
    proposals={r:{} for r in a.regs}
    pending=set(a.curves)
    for attempt in range(passes):
        groups_now={}
        for k,seq in choices.items():
            if k in pending and attempt<len(seq):
                groups_now.setdefault(seq[attempt],{})[k]=a.curves[k]
        if not groups_now:break
        log('search',attempt,{str(g):len(v) for g,v in groups_now.items()})
        for (r,i,d,e),curves in sorted(groups_now.items(),key=lambda p:
                                     (p[0][1],p[0][2]>0,p[0][0])):
            win,plane,_,_=openings[r]
            tools={t:m for (who,t),m in a.arms.items() if who==r}
            if any(not np.array_equal(m.mount,a.physical[r].mount) for m in tools.values()):
                raise ValueError('Distinct tool mount geometry')
            log('window',r,i,d,e,len(curves))
            file=folder/f'search-{attempt}-{r}-{i}-{d}-{e}.json'
            if state and file.name in state['files']:
                rec=read(file)
                log('restored',file.name)
            else:
                rec=recover_window_group(r,win[i],plane,curves,tools,hold(a.regs[r]),a.speeds,
                    lambda t,q:a.clear(r,t,q),lambda t,x,y,on:a.edge(r,t,tuple(x),tuple(y),on),
                    notify=lambda row:log('attempt',r,row),stroke_direction=d,entry_direction=e,learning=a.learning)
                a.learning.fit('recovery')
                save(file,rec)
                if state:
                    state['files'][file.name]=digest(file)
                    checkpoint(folder,state,a.learning,start)
            found[r].update(rec['trips'])
            for k,v in rec.get('proposals',{}).items():
                if k in rec['trips']:proposals[r][k]=v
            pending.difference_update(rec['trips'])
            log('recovered',r,len(rec['trips']),'remaining',len(pending))
            save(folder/'progress.json',dict(pending=sorted(pending),
                static_pass={who:list(rows)for who,rows in found.items()},joint_verified=False))
    if pending and passes>1:
        from recovery_transfer import extend_pending
        evidence=[]
        def record(k,r,counts):
            log('transfer',k,r,counts)
            evidence.append(dict(task=k,arm=r,counters=counts))
            if k in found[r]:
                pending.remove(k)
                save(folder/'progress.json',dict(pending=sorted(pending),
                    static_pass={who:list(rows) for who,rows in found.items()},joint_verified=False))
        extend_pending(a,choices,proposals,found,record)
        if pending:
            from end_recovery import recover_ends
            recover_ends(a,openings,choices,found,record)
        save(folder/'extension.json',evidence)
    return found


def chain(a,r,trips,log):
    from glueplan.wrist_reservation import _retime_trip
    from transfers import route_transfers
    if not trips:return hold(a.regs[r]),{}
    timed=[_retime_trip(p,r,a.arms,a.speeds,a.air,a.speed_ok,a.dry) for p in trips.values()]
    @lru_cache(36000)
    def check(t,key):
        return a.clear(r,t,np.asarray(key))
    def travel(t,x,y):
        return a.dry(r,t,x,y,a.edge(r,t,tuple(x),tuple(y),False))
    return route_transfers(timed,a.speeds,lambda t,q:check(t,tuple(q)),travel,notify=log)


def export(a,folder,paths):
    from glueplan.fleet_export import transitions
    events=[]
    for r,p in paths.items():
        if p['q7'][0]!=a.regs[r]['initial_q7'] or p['q7'][-1]!=p['q7'][0]:
            raise ValueError('Unclosed trip')
        for i,e in enumerate(transitions(r,p,a.regs[r]['initial_tool_symbol'])):
            q=e['q7'];tool=e['tool_symbol']
            x,d,b=a.arms[r,tool].process_point(q)
            events.append([e['time_s'],r,i,e['seam_id'],tool,e['event_code'],e['phase'],
                int(e['glue_on']),q[0]*1000,*np.rad2deg(q[1:]),*(x*1000),*(b*1000),*d])
    with (folder/'events.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        out=csv.writer(stream)
        out.writerow(['time_s','robot_id','robot_sequence','task_id','nozzle','event_code',
            'phase','simulated_gun_on','E1_mm',*[f'J{i}_deg'for i in range(1,7)],
            *[f'{k}_{v}_mm'for k in ('virtual','outlet')for v in 'xyz'],'axis_x','axis_y','axis_z'])
        out.writerows(sorted(events))


def run(source,folder,passes,prior=None,model_dir=None,resume=False):
    start=perf_counter()
    def log(*args):
        print(round(perf_counter()-start,2),*args,flush=True)
    folder.mkdir(parents=True,exist_ok=True)
    if (not resume and any(folder.iterdir())) or passes<1:raise ValueError('Require empty destination and positive passes')
    source=Path(source)
    zipped=source.suffix.lower()=='.zip'
    config=dict(passes=passes,sdk=glueplan.__version__,source=digest(source) if zipped else str(source.resolve()),
                prior=digest(Path(prior)) if prior else None,library=str(Path(model_dir).resolve()) if model_dir else None)
    state=restore(folder,config) if resume else dict(config=config,files={},previous_s=0.)
    a=Installation(folder/'station' if resume and zipped else source,folder)
    if resume:
        if state['identity']!=a.identity:raise ValueError('Different station')
        a.learning=Learning(folder,a.identity)
        if model_dir:a.learning.library=Path(model_dir)/a.identity/'weights.npz'
        reload_learning(a.learning,state['learning'])
        stats=read(folder/'input.json')
    else:
        a.learning=Learning(folder,a.identity,prior,model_dir)
        state['identity']=a.identity
        stats=dict(identity=a.identity,active=len(a.curves),deferred=a.deferred,
              initial=a.initial,rails={r:v['fixed_e1_interval_m']for r,v in a.regs.items()},
              preparation_s=perf_counter()-start,controller_certified=False)
        save(folder/'input.json',stats)
        state['files']['input.json']=digest(folder/'input.json')
    log('prepared',a.identity,len(a.curves))
    if 'found.json' in state['files']:
        found=read(folder/'found.json')
    else:
        found=solve(a,folder,log,passes=passes,state=state,start=start)
        save(folder/'found.json',found)
        state['files']['found.json']=digest(folder/'found.json')
        checkpoint(folder,state,a.learning,start)
    owner={k:r for r,ts in found.items() for k in ts}
    stats.update(learning=read(folder/'learning.json'),static_pass=owner,pending=sorted(set(a.curves)-set(owner)),
                 joint_verified=False,scheduled=0)
    if owner:
        from simultaneous import synchronize
        paths={}
        for r,trips in found.items():
            file=folder/f'chain-{r}.json'
            if file.name in state['files']:
                p=read(file)['path']
            else:
                p,info=chain(a,r,trips,log)
                save(file,dict(path=p,info=info))
                state['files'][file.name]=digest(file)
                checkpoint(folder,state,a.learning,start)
            paths[r]=p
        horizon=sum(p['time_s'][-1]for p in paths.values())+1.
        result=synchronize(paths,a.pose,a.distance,horizon=horizon,
                          probe=(a.direct,a.separation),notify=log,learning=Coordination(a.learning,a.physical))
        a.learning.save()
        if result is None:
            # The path order is fixed. Only the four release times may vary.
            from offsets import releases
            log('launch_search')
            result=releases(paths,a.pose,a.distance,probe=(a.direct,a.separation),notify=log)
        if result and result['report']['passed']:
            from simultaneous import improve_schedule
            result=improve_schedule(paths,result,a.pose,a.distance,probe=(a.direct,a.separation),
                notify=log,learning=Coordination(a.learning,a.physical))
            actual=[(e['task'],r)for r,p in result['paths'].items()for e in p['events']
                    if e['phase']=='glue']
            if sorted(actual)!=sorted(owner.items()):raise ValueError('Task coverage changed')
            export(a,folder,result['paths'])
            save(folder/'clock.json',result)
            stats.update(joint_verified=True,scheduled=len(actual),report=result['report'])
    a.learning.save()
    stats['training']=read(folder/'training.json')
    stats['trained_heads']=[k for k,v in stats['training']['revision'].items()
                            if v>stats['training']['previous'][k]]
    stats.update(wall_s=state['previous_s']+perf_counter()-start,resumed=resume)
    save(folder/'summary.json',stats)
    (folder/'checkpoint.json').unlink()
    (folder/'found.json').unlink()
    log('finished',len(owner),stats['scheduled'],stats['active'])
    return stats


def train_station(source,folder,*,passes=2,model_dir=None,cold=False,prior=None,resume=False):
    """Import and solve one new job in a fresh worker process per installation.

    Keep the latest parameters per registered station next to the run folders.
    An explicitly cold study never reads or updates that shared directory.
    """
    source,folder=Path(source),Path(folder)
    if sum([cold,model_dir is not None,prior is not None])>1:
        raise ValueError('Choose one initialization mode')
    if not cold and model_dir is None and prior is None:
        model_dir=folder.resolve().parent/'station_models'
    return run(source,folder,passes,prior,model_dir,resume=resume)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('station',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--passes',type=int,default=2,help='Direct arm trials per curve. With multiple passes, also transfer from all eligible arms in this run.')
    weights=parser.add_mutually_exclusive_group()
    weights.add_argument('--cold',action='store_true',help='Isolate this study from the station model library')
    weights.add_argument('--model-dir',type=Path,help='Maintain the latest weights per station automatically')
    weights.add_argument('--learn-from',type=Path,help='Same station weights.npz, without any solved paths')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    train_station(args.station,args.folder,passes=args.passes,prior=args.learn_from,
                  cold=args.cold,model_dir=args.model_dir,resume=args.resume)
