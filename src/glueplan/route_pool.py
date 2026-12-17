"""Reuse the static candidates of trusted, same-station local searches."""
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory


def combine_route_candidates(providers):
    """Pool independent searches of one unchanged station, without reusing any schedule."""
    domains=('schema','profile_id','physical_components','base_frames')
    first=providers[0]
    if first['schema']!='user_entry_mode_feedback/v1':
        raise ValueError('unknown route candidate format')
    modes={};paths={};refs={}
    def path_identity(row):
        # The same sampled motion may have been measured in two local searches.
        # Keep one coherent receipt, never splice observation indices across runs.
        proof={k:v for k,v in row['static_component'].items()
               if k not in ('observation_file','source_result_file')}
        receipt={k:v for k,v in row.get('receipt',{}).items() if k!='observations'}
        motion={k:v for k,v in row.items()
                if k not in ('source_slices','receipt','static_component')}
        anchor=motion.get('anchor_source')
        # Independent ingress searches may reach the same anchor by different
        # prefixes. Compare the local edge with its physical anchor and tool,
        # retaining the first complete record including its prefix references.
        if (motion.get('phase')=='closed_gun_entry' and isinstance(anchor,dict)
                and anchor.get('anchor_q7') and anchor.get('anchor_tool_symbol')
                and anchor.get('initial_prefix_current_sampling_verified') is False
                and motion.get('initial_prefix_current_sampling_verified') is not True):
            motion['anchor_source']={k:v for k,v in anchor.items()
                    if k not in ('input','anchor_id','initial_air_path_sha256')}
        return proof,receipt,motion
    def put(store,key,value):
        if key in store and store[key]!=value:
            if store is paths and path_identity(store[key])==path_identity(value):
                return
            raise ValueError(f'contradictory candidate {key}')
        store[key]=value
    for provider in providers:
        if any(provider[key]!=first[key] for key in domains):
            raise ValueError('different station or rail calibration')
        for task,ref in provider['source_task_references'].items():
            put(refs,task,ref)
        for field,key,target in [('modes','mode_id',modes),('paths','air_path_id',paths)]:
            for row in provider[field]:
                proof=row['static_component']
                if (proof.get('current_required_sampling_complete') is not True
                        or proof.get('body_shifts_m')!=[0.,-.001,.001]
                        or proof.get('thresholds_m')!=dict(body=.001,self=.001)):
                    raise ValueError('incomplete static geometry coverage')
                if row['robot_id'] not in first['base_frames']:
                    raise ValueError('unknown robot')
                if field=='modes':
                    if (row['task_id'] not in provider['source_task_references']
                            or row.get('body_self_verified') is not True
                            or row.get('whole_process_reachable') is not True
                            or row.get('source_points_and_order_unchanged') is not True):
                        raise ValueError('unverified process candidate')
                else:
                    gun=row['glue_on']
                    if gun is not False and not (isinstance(gun,list) and len(gun)==len(row['q7'])
                            and all(v is False for v in gun)):
                        raise ValueError('air segment includes spray or lacks a state')
                put(target,row[key],dict(row,joint_verified=False,accepted=False))
    return dict({key:first[key] for key in domains},source_task_references=refs,
        modes=list(modes.values()),paths=list(paths.values()),joint_evidence_inherited=False)


def _read_recovered_pool(filename):
    """Check locally produced static observations against every proposed pose."""
    import math
    path = Path(filename).resolve()
    raw = path.read_bytes()
    pool = json.loads(raw)
    if not pool['modes'] or not pool['paths'] or pool.get('joint_evidence_inherited') is not False:
        raise ValueError('Expected independent single-arm recovery evidence')
    scene = hashlib.sha256(json.dumps(
        dict(physical=pool['physical_components'], frames=pool['base_frames']),
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    observations = {}
    records = {}
    for item in [*pool['modes'], *pool['paths']]:
        proof = item['static_component']
        if (item.get('body_self_verified') is not True or item.get('current_numeric_pass') is not True
                or proof.get('physical_scene') != scene or proof.get('joint_time_inherited') is not False):
            raise ValueError('Recovery belongs to another geometry or lacks static evidence')
        name = proof['observation_file']
        if name not in observations:
            poses = {}
            with Path(name).open(encoding='utf8') as stream:
                for line in stream:
                    obs = json.loads(line)
                    if obs['observation_id'] in poses:
                        raise ValueError('Repeated static observation ID')
                    poses[obs['observation_id']] = obs
            observations[name] = poses
        source = proof['source_result_file']
        if source not in records:
            records[source] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        trajectory = item.get('process', item)
        q, times = trajectory['q7'], trajectory['time_s']
        if (not q or len(q) != len(times) or times[0] != 0 or
                len(q) != len(proof['observation_ids']) or not all(math.isfinite(t) for t in times)):
            raise ValueError('Incomplete recovery trajectory')
        if 'process' in item:
            if item['generation_metadata']['single_review_sha256'] != records[source]:
                raise ValueError('Recovery review changed')
            u = trajectory['source_u']
            if (len(u) != len(q) or u[0] != 0 or u[-1] != 1
                    or not all(a < b for a,b in zip(u,u[1:]))):
                raise ValueError('Recovery must follow the ordered source path')
        elif item.get('tool_symbols') != [item['tool_symbol']]*len(q):
            raise ValueError('Unverified tool on recovered air path')
        for i, (pose, ident) in enumerate(zip(q, proof['observation_ids'])):
            obs = observations[name].get(ident)
            if (not obs or obs.get('valid') is not True or obs['physical_scene'] != scene
                    or obs['robot_id'] != item['robot_id'] or obs['tool_symbol'] != item['tool_symbol']
                    or obs['q7'] != pose or len(pose) != 7 or not all(map(math.isfinite, pose))):
                raise ValueError('Pose is not bound to its recovery observation')
            shifts = obs['body_scenarios']
            if (len(shifts) != 3 or {s['shift_m'] for s in shifts} != {0.,-.001,.001}
                    or not math.isfinite(obs['self_lower_bound_m']) or obs['self_lower_bound_m'] < .001
                    or not all(s['status'] == 'separated' and math.isfinite(s['lower_bound_m'])
                               and s['lower_bound_m'] >= .001 for s in shifts)):
                raise ValueError('Insufficient recovery clearance')
            if i and (not 0 < times[i]-times[i-1] <= .025+1e-10 or
                      any(abs(a-b) > lim+1e-10 for a,b,lim in zip(q[i-1], pose, (.004,)+(.01,)*6))):
                raise ValueError('Recovery sampling gap')
    return pool, dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                      reviews=records, tasks=sorted({m['task_id'] for m in pool['modes']}))


def prepare_route_pool(destination, catalog, prior_runs, *, recovered_pools=()):
    """Combine (results directory, run ID) pairs before the first allocation."""
    destination=Path(destination)
    target=destination/'paper_mode_feedback'
    if target.exists() or (destination/'paper_closed_loop').exists():
        raise FileExistsError("Start with a fresh results directory")
    binding=next(a['constraint'] for a in catalog['paper_planning_algorithms']
                 if a['id']=='paper_closed_loop_shared')
    profile=catalog['planning_profile_id']
    providers=[];edges={};inputs=[];seen=set()
    def prior(folder,run,physical):
        if not re.fullmatch('[0-9a-f]{32}',run):
            raise ValueError('Expected a local run ID')
        path=folder/'paper_closed_loop'/run
        row=json.loads((path/'result.json').read_bytes())
        if (row['run_id']!=run or row['scenario_id']!=catalog['scenario_id'] or
                row['planning_profile_id']!=profile or row['constraint']!=binding or
                row['physical_components']!=physical):
            raise ValueError('The prior run belongs to a different station, route or constraint')
        return path,row
    for directory,run in prior_runs:
        folder=Path(directory).resolve()
        if folder in seen:raise ValueError('Use one run per source results directory')
        seen.add(folder)
        raw=(folder/'paper_mode_feedback/provider.json').read_bytes()
        p=json.loads(raw)
        if p['profile_id']!=profile:raise ValueError('Different planning profile')
        _,row=prior(folder,run,p['physical_components'])
        providers.append(p)
        records=[]
        for ident in [*row.get('identical_geometry_source_run_ids',[]),run]:
            d,_=prior(folder,ident,p['physical_components'])
            path=d/'static_edges.json'
            if not path.exists():continue
            blob=path.read_bytes()
            records.append(dict(run_id=ident,sha256=hashlib.sha256(blob).hexdigest()))
            for key,receipt in json.loads(blob).items():
                if receipt.get('status')=='passed':
                    edges.setdefault(key,receipt)
        inputs.append(dict(directory=str(folder),run_id=run,
            provider_sha256=hashlib.sha256(raw).hexdigest(),static_receipts=records))
    if not providers:raise ValueError('No local searches selected')
    recovered = []
    for filename in recovered_pools:
        pool, record = _read_recovered_pool(filename)
        providers.append(pool)
        recovered.append(record)
    combined=combine_route_candidates(providers)
    for row in [*combined['modes'],*combined['paths']]:
        if not Path(row['static_component']['observation_file']).is_file():
            raise FileNotFoundError('Original geometry observations must remain accessible')
    evidence=dict(physical_components=combined['physical_components'],constraint=binding,edges=edges)
    summary=dict(sources=inputs,recovered=recovered,unique_tasks=len({m['task_id'] for m in combined['modes']}),
                 modes=len(combined['modes']),paths=len(combined['paths']),
                 static_edges=len(edges),joint_evidence_inherited=False)
    destination.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        stage=Path(tmp)/'pool'
        stage.mkdir()
        for name,content in [('provider',combined),('pooled_static',evidence),('sources',summary)]:
            (stage/(name+'.json')).write_text(json.dumps(content,separators=(',',':'),
                ensure_ascii=False,allow_nan=False),encoding='utf8')
        stage.rename(target)
    return summary

