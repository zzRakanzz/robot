"""Score a timing alternative using commands up to the forecast cutoff."""
from bisect import bisect_right
from math import isfinite
import numpy as np
from ._engine.workspace.abb_planner_release.backend.temporal_reservation_ranker import HISTORY


def command_at(path,t):
    times=path['time_s']
    j=bisect_right(times,t)
    if j==0:
        raise ValueError('Negative command time')
    q=np.asarray(path['q7'][j-1],float)
    if j==len(times):
        return dict(q7=q,tool=path['events'][-1]['tool'],phase='hold',glue_on=False)
    q=q+(path['q7'][j]-q)*((t-times[j-1])/(times[j]-times[j-1]))
    event=next(e for e in path['events'] if e['start']<=t<e['end'])
    phase=event['phase']
    return dict(q7=q,tool=event['tool'],glue_on=phase=='glue',
                phase={'glue':'process','wait':'hold'}.get(phase,phase))


def station_ranker(profile, load_arm):
    """Called in the station worker after the kinematics backend is loaded."""
    from pathlib import Path
    from temporal_reservation_policy import TemporalProposalRanker
    checkpoint=Path(__file__).parent/'_engine/workspace/abb_planner_release/backend/neural_temporal/temporal_ranker.npz'
    ranker=TemporalProposalRanker(checkpoint,profile,load_arm)
    ranker.bind_registered_axes()
    return ranker


def forecast_shift(paths, pair, when, ranker, *, sample_s=.05):
    """Use only commands up to the cutoff in a fixed, registered pair reference."""
    if not isfinite(sample_s) or sample_s<=0 or not isfinite(when) or when<0:
        raise ValueError('Invalid sampling interval or conflict time')
    cutoff=when-ranker.model.forecast_horizon_s
    if cutoff<0 or ranker.disabled_reason:
        return None
    a,b=pair
    def state(r,t):
        row=command_at(paths[r],t)
        tool=row.pop('tool')
        row['tool_symbol']=ranker.initial_tools[r] if tool is None else tool
        return row
    history=[]
    for i in reversed(range(HISTORY)):
        t=cutoff-i*sample_s
        if t>=0:
            history.append(dict(time_s=t,robot_a=a,robot_b=b,
                                state_a=state(a,t),state_b=state(b,t)))
    return ranker.score_commands(history)


def reservation_forecast(ranker, *, before_s=2., after_s=10.,
                         interval_s=.25, sample_s=.05):
    """Rank one consistent shift across an interval around a rejected sample."""
    if (not all(isfinite(v) for v in (before_s,after_s,interval_s,sample_s))
            or min(before_s,after_s)<0 or min(interval_s,sample_s)<=0):
        raise ValueError('Invalid reservation window')
    def score(paths,pair,when):
        end=max(paths[r]['time_s'][-1] for r in pair)
        offsets=np.unique(np.r_[np.arange(-before_s,after_s,interval_s),0.,after_s])
        peak=None
        for offset in offsets:
            t=float(when+offset)
            if not 0<=t<=end:
                continue
            result=forecast_shift(paths,pair,t,ranker,sample_s=sample_s)
            if result is not None and (peak is None or result['collision_risk_score']>peak['collision_risk_score']):
                peak=dict(result,peak_time_s=t)
        return peak
    return score
