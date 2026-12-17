"""Read a specifically labelled, independently checked four-nozzle process excerpt."""
import gzip
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from dynamic_playback import model_data, encode_playback

def load_excerpt(station):
    root=Path(__file__).with_name('cross_side_data')
    blob=(root/'field_excerpt.json.gz').read_bytes()
    data=json.loads(gzip.decompress(blob))
    t=data['times_s'];duration=data['duration_s'];tracks=data['tracks'];pairs=data['pair_clearances_m']
    if (data['scope']!='synchronous_dispensing_excerpt' or data['closed_loop_verified'] or data['full_schedule'] or
        data['scene_id']!=station.pose_fingerprint or set(tracks)!=set(station.robots) or len(tracks)!=4 or
        t[0]!=0 or t[-1]!=duration or not all(0<b-a<=.02500001 for a,b in zip(t,t[1:]))):
        raise ValueError('独立沿胶片段与当前工站或时间轴不一致。')
    parent=root/'field_3200/rail_aware/command_blocks.json'
    if hashlib.sha256(parent.read_bytes()).hexdigest()!=data['source_commands_sha256']:
        raise ValueError('独立片段的原始七轴指令已变更。')
    if set(pairs)!={a+'-'+b for a,b in combinations(sorted(tracks),2)} or any(
        len(v)!=len(t) or any(not math.isfinite(g) or g<.007 for g in v) for v in pairs.values()
    ):raise ValueError('四臂六对净距证据不完整。')
    model,robots=model_data(station,{v['tool_symbol'] for v in tracks.values()})
    packed=[];routes=[];key='excerpt_'+hashlib.sha256(blob).hexdigest()[:16]
    for rid,row in tracks.items():
        q=row['q'];ts=row['t_s']
        if len(q)!=len(ts) or len(q)<2 or any(len(sample)!=7 for sample in q) or ts[0]!=0 or ts[-1]!=duration:
            raise ValueError('独立片段的七轴数据不完整。')
        robots[rid]['park_q']=q[0]
        routes.append(dict(robot_id=rid,seam_id=row['seam_id'],candidate_id=row['source_candidate_id'],start_s=0,
            end_s=duration,tool_symbol=row['tool_symbol'],phases=[dict(name='dispense',start_s=0,end_s=duration,
            sample_count=len(q),sample_offset=len(packed))]))
        packed.extend([[time,*config] for time,config in zip(ts,q)])
    return encode_playback(dict(id=key,run_id=key,allocation_run_id=None,playback_id=key,scope=data['scope'],
        closed_loop_verified=False,full_schedule=False,start_s=0,duration_s=duration,
        minimum_interrobot_mm=min(min(v) for v in pairs.values())*1000,source_commands_sha256=data['source_commands_sha256'],
        active_robot_ids=sorted(tracks),hold_previous=True,robots=robots,kinematics=model,trajectories=routes),packed)
